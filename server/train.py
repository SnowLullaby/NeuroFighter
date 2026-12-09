import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from threadpoolctl import threadpool_limits

from download_data import subjects
from eeg import (FS, WINDOW, HOP, CALIBRATION, CLASSES, RUNS, NODES,
                 PREPROCESS, open_edf, recording_id, class_id, motor_indices,
                 native_bounds, to_160, sample_count, calibrate, covariances,
                 align, csp_features, probabilities, logcov_features, direct_probabilities)

def extract(path, channels, training, trial_windows=False):
    _, run = recording_id(path)
    raw, channels, picks = open_edf(path, channels)
    try:
        sfreq = raw.info['sfreq']
        data = raw.get_data(picks=picks) * 1e6
        labels = np.full(sample_count(raw), -1, dtype=np.int8)
        intervals = []
        for ann in raw.annotations:
            label = class_id(run, str(ann['description']))
            onset = float(ann['onset']) - raw.first_time
            start = max(0, round(onset * FS))
            stop = min(len(labels), round((onset + float(ann['duration'])) * FS))
            if label >= 0 and stop > start:
                offset = HOP if training and label != 0 else 0
                labels[min(stop, start + offset):stop] = label
                intervals.append((start, stop, label))
        if len(labels) < CALIBRATION or not np.all(labels[:CALIBRATION] == 0):
            raise ValueError('First 3 seconds are not labeled rest')

        def segment(start, stop):
            a, b = native_bounds(start, stop, sfreq)
            return to_160(data[:, a:b], sfreq)

        indices = motor_indices(channels)
        baseline, whitening = calibrate(segment(0, CALIBRATION), indices)
        starts = range(CALIBRATION, len(labels) - WINDOW + 1, HOP * (2 if training else 1))
        if training and trial_windows:
            starts = []
            for a, b, label in intervals:
                positions = range(max(CALIBRATION, a + HOP), b - WINDOW + 1, WINDOW)
                starts.extend(positions if label == 0 else positions[:1])
        valid = [s for s in starts if labels[s] >= 0 and np.all(labels[s:s + WINDOW] == labels[s])]
        if not valid:
            raise ValueError('No valid windows after calibration')
        windows = np.stack([segment(s, s + WINDOW) for s in valid])
        return covariances(windows, indices), labels[valid].astype(np.int64), baseline, whitening, channels
    finally:
        raw.close()

def collect(paths, channels=None, training=False, trial_windows=False, verbose=True):
    batches, records = [], []
    for i, path in enumerate(paths, 1):
        try:
            cov, y, base, white, channels = extract(path, channels, training, trial_windows)
        except (ValueError, OSError, RuntimeError) as error:
            print('SKIP', path, error, flush=True)
            continue
        ids = np.full(len(y), len(batches), dtype=np.int32)
        batches.append((cov, y, base, white, ids))
        records.append({'file': str(path), 'name': path.name,
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'subject': recording_id(path)[0], 'windows': len(y)})
        if verbose and (i % 20 == 0 or i == len(paths)):
            print(f'  files {i}/{len(paths)}', flush=True)
    if not batches:
        raise ValueError('Missing classes in split')
    covs, targets, bases, whitenings, ids = zip(*batches)
    y = np.concatenate(targets)
    if set(y) != set(range(len(CLASSES))):
        raise ValueError('Missing classes in split')
    return (np.concatenate(covs), y, np.stack(bases), np.stack(whitenings), np.concatenate(ids)), channels, records

def prepare(dataset, mode, bands=(0, 1, 2)):
    cov, y, bases, whitenings, ids = dataset
    cov = cov[:, bands]
    if mode == 'ea':
        cov = align(cov, whitenings[:, bands][ids])
    reference = bases[:, bands][ids] if mode == 'rest' else None
    return cov, y, reference

def fit_node(cov, y, reference, groups, components):
    left, right = groups
    mask = np.isin(y, left + right)
    normalized = cov[mask]
    normalized /= np.maximum(np.trace(normalized, axis1=-2, axis2=-1), 1e-8)[..., None, None]
    labels = y[mask]
    means = [np.mean([normalized[labels == k].mean(axis=0) for k in group], axis=0)
             for group in groups]
    filters = []
    for a, b in zip(*means):
        eye = np.eye(len(a)) / len(a)
        a, b = 0.9 * a + 0.1 * eye, 0.9 * b + 0.1 * eye
        _, vectors = eigh(a, a + b)
        half = components // 2
        filters.append(vectors[:, np.r_[0:half, -half:0]])
    filters = np.asarray(filters, dtype=np.float32)
    x = csp_features(cov[mask], filters, None if reference is None else reference[mask])
    priors = np.array([len(left), len(right)], dtype=float)
    priors /= priors.sum()
    lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto', priors=priors)
    lda.fit(x, np.isin(labels, right).astype(int))
    return filters, lda.coef_[0].astype(np.float32), np.float32(lda.intercept_[0])

def model_probs(kind, nodes, cov, reference):
    if kind == 'csp':
        return probabilities(nodes, cov, reference)
    return direct_probabilities(*nodes, cov)

def evaluate(mode, bands, kind, components, classifier, nodes, y, pred, vy, vpred):
    return dict(mode=mode, bands=list(bands), kind=kind, components=components,
                classifier=classifier, train=float(balanced_accuracy_score(y, pred)),
                val=float(balanced_accuracy_score(vy, vpred))), nodes

def candidates(train, val, screening=False):
    setups = [('raw', (3,), (4,)), ('rest', (3,), (4,)),
              ('ea', (0, 1, 2), (4,)), ('ea', (3,), (4,))]
    if not screening:
        setups += [('raw', (0, 1, 2), (4,)), ('rest', (0, 1, 2), (4, 8, 12, 16)),
                   ('ea', (0, 1, 2), (8, 12, 16)), ('ea', (0, 1, 2, 3), (4, 8))]
    for mode, bands, sizes in setups:
        cov, y, ref = prepare(train, mode, bands)
        vcov, vy, vref = prepare(val, mode, bands)
        for size in sizes:
            nodes = [fit_node(cov, y, ref, groups, size) for groups in NODES]
            yield evaluate(mode, bands, 'csp', size, 'lda', nodes,
                           y, probabilities(nodes, cov, ref).argmax(1),
                           vy, probabilities(nodes, vcov, vref).argmax(1))
    band_sets = [(0, 1, 2)] if screening else [(0, 1, 2), (3,), (0, 1, 2, 3)]
    for bands in band_sets:
        cov, y, _ = prepare(train, 'ea', bands)
        vcov, vy, _ = prepare(val, 'ea', bands)
        x, vx = logcov_features(cov), logcov_features(vcov)
        for name, nodes in fit_logcov(x, y, screening):
            weights, bias = nodes
            yield evaluate('ea', bands, 'logcov', None, name, nodes,
                           y, (x @ weights.T + bias).argmax(1),
                           vy, (vx @ weights.T + bias).argmax(1))

def fit_logcov(x, y, screening):
    lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                                    priors=np.full(len(CLASSES), 1 / len(CLASSES)))
    lda.fit(x, y)
    yield 'lda', (lda.coef_.astype(np.float32), lda.intercept_.astype(np.float32))
    if screening:
        return
    mean = x.mean(axis=0, dtype=np.float64)
    std = np.maximum(x.std(axis=0, dtype=np.float64), 1e-6)
    scaled = (x - mean) / std
    for c in (0.001, 0.01, 0.1):
        lr = LogisticRegression(C=c, class_weight='balanced', max_iter=500)
        lr.fit(scaled, y)
        weights = lr.coef_ / std
        bias = lr.intercept_ - weights @ mean
        yield f'logistic-C{c:g}', (weights.astype(np.float32), bias.astype(np.float32))

def choose_model(train, val, personal=False, screening=False):
    best, history = None, []
    for row, nodes in candidates(train, val, screening):
        history.append(row)
        if not screening:
            print(f"{row['mode']}/{tuple(row['bands'])}/{row['kind']}/{row['components']}/{row['classifier']}: "
                  f"train={row['train']:.4f}, val={row['val']:.4f}", flush=True)
        if (personal or row['mode'] != 'raw') and (best is None or row['val'] > best[0]['val']):
            best = row, nodes
    return best, history

def index_files(data, people=None):
    files = {}
    for path in sorted(data.rglob('*.edf')):
        try:
            subject, run = recording_id(path)
        except ValueError:
            continue
        if run not in RUNS or (people is not None and subject not in people):
            continue
        if (subject, run) in files:
            raise ValueError(f'Duplicate recording: {path}')
        files[subject, run] = path
    return files

def personal_files(args):
    all_files = index_files(args.data)
    def split(subject):
        return {name: [all_files[subject, r] for r in runs] for name, runs in
                [('train', (4, 6)), ('val', (12, 14)), ('test', (8, 10))]}
    if args.personal_subject:
        return split(args.personal_subject), [], args.personal_subject
    ranking = []
    for subject in subjects(args.subjects):
        try:
            files = split(subject)
            train, channels, _ = collect(files['train'], training=True, trial_windows=True, verbose=False)
            val, _, _ = collect(files['val'], channels, verbose=False)
            (row, _), _ = choose_model(train, val, personal=True, screening=True)
            ranking.append({'subject': subject, 'validation': row['val'], 'model': row})
            print(f'S{subject:03d}: validation={row["val"]:.4f}', flush=True)
        except (KeyError, ValueError, OSError, RuntimeError) as error:
            print(f'SKIP S{subject:03d}: {error}', flush=True)
    if not ranking:
        raise ValueError('No eligible subject for personal training')
    ranking.sort(key=lambda row: row['validation'], reverse=True)
    subject = ranking[0]['subject']
    print(f'Selected subject S{subject:03d} using validation only', flush=True)
    return split(subject), ranking, subject

def split_files(args):
    all_s, val_s, test_s = map(set, (subjects(args.subjects), subjects(args.val_subjects), subjects(args.test_subjects)))
    if not (all_s - val_s - test_s) or not val_s or not test_s or val_s & test_s or not (val_s | test_s) <= all_s:
        raise ValueError('Invalid subject split')
    splits = {name: [] for name in ('train', 'val', 'test')}
    for (subject, run), path in index_files(args.data, all_s).items():
        name = 'val' if subject in val_s else 'test' if subject in test_s else 'train'
        splits[name].append(path)
    print('EDF files:', {k: len(v) for k, v in splits.items()}, flush=True)
    return splits

def save_results(args, selected, nodes, history, subject, ranking, channels, manifest, y, pred, start):
    report = classification_report(y, pred, labels=list(range(5)), target_names=CLASSES, zero_division=0)
    print(report)
    cm = confusion_matrix(y, pred, labels=list(range(5)))
    metrics = dict(accuracy=float(accuracy_score(y, pred)),
                   balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                   macro_f1=float(f1_score(y, pred, average='macro', zero_division=0)),
                   confusion_matrix=cm.tolist(), selected=selected['mode'],
                   kind=selected['kind'], components=selected['components'],
                   history=history, test_windows=len(y), bands=selected['bands'],
                   classifier=selected['classifier'], personal_subject=subject,
                   validation_balanced_accuracy=selected['val'],
                   elapsed_seconds=round(perf_counter() - start, 2),
                   note='Initial rest excluded; fully labeled windows only. Personal mode uses held-out runs of selected subject, not unseen subjects.')
    args.results.mkdir(parents=True, exist_ok=True)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    reports = {'metrics': metrics, 'split': manifest}
    if ranking:
        reports['subject_screen'] = ranking
    for name, value in reports.items():
        (args.results / f'{name}.json').write_text(json.dumps(value, indent=2), encoding='utf-8')
    (args.results / 'classification_report.txt').write_text(report, encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(xticks_rotation=45)
    plt.tight_layout()
    plt.savefig(args.results / 'confusion_matrix.png', dpi=150)
    plt.close()
    checkpoint = {key: selected[key] for key in ('mode', 'kind', 'components', 'bands', 'classifier')}
    checkpoint.update(format=7, preprocess=PREPROCESS, personal_subject=subject, channels=channels,
                      classes=CLASSES, fs=FS, window=WINDOW, hop=HOP, calibration=CALIBRATION, manifest=manifest)
    if selected['kind'] == 'csp':
        checkpoint['nodes'] = [dict(zip(('filters', 'weights', 'bias'), map(torch.as_tensor, node)))
                               for node in nodes]
    else:
        checkpoint.update(dict(zip(('weights', 'bias'), map(torch.as_tensor, nodes))))
    torch.save(checkpoint, args.model)
    print('Saved', args.model, 'test balanced accuracy:', metrics['balanced_accuracy'],
          'elapsed seconds:', metrics['elapsed_seconds'], flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--model', type=Path, default=Path('models/model.pt'))
    p.add_argument('--results', type=Path, default=Path('results'))
    for name, default in [('subjects', '1-109'), ('val-subjects', '37-43'), ('test-subjects', '44-50')]:
        p.add_argument('--' + name, default=default)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--personal-subject', type=int)
    group.add_argument('--screen-personal', action='store_true')
    args = p.parse_args()
    start = perf_counter()
    personal = args.personal_subject is not None or args.screen_personal
    splits, ranking, subject = personal_files(args) if personal else (split_files(args), [], None)
    print('Extracting train features...', flush=True)
    train, channels, tr = collect(splits['train'], training=True, trial_windows=personal)
    print('Extracting validation features...', flush=True)
    val, _, va = collect(splits['val'], channels)
    print('Train/val windows:', len(train[1]), len(val[1]), flush=True)
    (selected, nodes), history = choose_model(train, val, personal)
    print('Selected:', selected, flush=True)
    del train, val
    print('Extracting test features...', flush=True)
    test, _, te = collect(splits['test'], channels)
    manifest = {'train': tr, 'val': va, 'test': te}
    train_hashes, val_hashes, test_hashes = ({r['sha256'] for r in records} for records in manifest.values())
    if train_hashes & val_hashes or train_hashes & test_hashes or val_hashes & test_hashes:
        raise ValueError('Duplicate file contents across splits')
    cov, y, reference = prepare(test, selected['mode'], tuple(selected['bands']))
    pred = model_probs(selected['kind'], nodes, cov, reference).argmax(1)
    save_results(args, selected, nodes, history, subject, ranking, channels, manifest, y, pred, start)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
