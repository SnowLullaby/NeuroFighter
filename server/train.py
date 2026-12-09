import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report
from eeg import *
from download_data import subjects


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def extract(path, expected):
    subject, run = recording_id(path)
    raw, channels, picks = open_edf(path, expected)
    try:
        x = raw.get_data(picks=picks).astype(np.float32) * 1e6
        y = np.full(raw.n_times, -1, dtype=np.int8)
        for a in raw.annotations:
            c = class_id(run, str(a['description']))
            if c < 0:
                continue
            onset = float(a['onset']) - raw.first_time
            start = max(0, round(onset * FS))
            end = min(raw.n_times, round((onset + float(a['duration'])) * FS))
            if end > start:
                y[start:end] = c
        windows, labels = [], []
        for end in range(WINDOW, raw.n_times + 1, HOP):
            label = y[end-WINDOW:end]
            if label[0] >= 0 and np.all(label == label[0]):
                windows.append(x[:,end-WINDOW:end])
                labels.append(int(label[0]))
        if not windows:
            raise ValueError('No fully labeled windows')
        return preprocess(np.stack(windows)), np.asarray(labels, dtype=np.int64), channels
    finally:
        raw.close()


def collect(paths, channels):
    xs, ys, records = [], [], []
    for path in paths:
        try:
            x, y, channels = extract(path, channels)
        except (ValueError, OSError, RuntimeError) as e:
            print('SKIP', path, e, flush=True)
            continue
        xs.append(x); ys.append(y)
        records.append({'file': str(path), 'name': path.name, 'sha256': digest(path),
                        'subject': recording_id(path)[0], 'windows': len(y)})
    if not xs:
        raise ValueError('Empty split: download more valid data')
    x, y = np.concatenate(xs), np.concatenate(ys)
    if set(y.tolist()) != set(range(len(CLASSES))):
        raise ValueError('Split lacks one or more classes; need both run types')
    return x, y, channels, records


def loader(x, y, batch, shuffle=False):
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=batch, shuffle=shuffle)


@torch.inference_mode()
def evaluate(model, dl, device):
    model.eval()
    y, pred = [], []
    for x, labels in dl:
        pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
        y.extend(labels.tolist())
    return np.asarray(y), np.asarray(pred)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--model', type=Path, default=Path('models/model.pt'))
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--subjects', default='1-12')
    p.add_argument('--val-subjects', default='3,4')
    p.add_argument('--test-subjects', default='5,6')
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    args = p.parse_args()
    if min(args.epochs, args.patience, args.batch) < 1:
        p.error('epochs, patience and batch must be positive')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    all_s, val_s, test_s = map(set, [subjects(args.subjects), subjects(args.val_subjects), subjects(args.test_subjects)])
    train_s = all_s - val_s - test_s
    if not train_s or val_s & test_s or not (val_s | test_s) <= all_s:
        p.error('Train/val/test must be nonempty disjoint subject groups')
    splits = {k: [] for k in ('train','val','test')}
    seen = set()
    for path in sorted(args.data.rglob('*.edf')):
        try:
            s, run = recording_id(path)
        except ValueError:
            continue
        if s not in all_s or run not in RUNS:
            continue
        if (s,run) in seen:
            raise ValueError(f'Duplicate recording: {path}')
        seen.add((s,run))
        splits['val' if s in val_s else 'test' if s in test_s else 'train'].append(path)
    x,y,channels,tr = collect(splits['train'], None)
    xv,yv,_,va = collect(splits['val'], channels)
    xt,yt,_,te = collect(splits['test'], channels)
    if ({r['sha256'] for r in tr} & {r['sha256'] for r in va+te}
            or {r['sha256'] for r in va} & {r['sha256'] for r in te}):
        raise ValueError('Duplicate file contents across splits')
    device = torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device)
    print('Device:', device, 'windows:', len(y),len(yv),len(yt), flush=True)
    model = EEGNet().to(device)
    counts = np.bincount(y, minlength=5)
    weights = torch.tensor(len(y)/(5*counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=.0005,
        weight_decay=.005
    )

    dl, vl, tl = loader(x,y,args.batch,True),loader(xv,yv,args.batch),loader(xt,yt,args.batch)
    best, bad, state, history = -1.,0,None,[]
    for epoch in range(1,args.epochs+1):
        model.train(); total=0.
        for xb,yb in dl:
            opt.zero_grad(); loss=loss_fn(model(xb.to(device)),yb.to(device))
            loss.backward(); opt.step(); total+=loss.item()*len(yb)
        truth, pred = evaluate(model,vl,device)
        score = float(balanced_accuracy_score(truth,pred))
        history.append({'epoch':epoch,'loss':total/len(y),'val_balanced_accuracy':score})
        print(f'Epoch {epoch}: loss={total/len(y):.4f}, val balanced accuracy={score:.3f}',flush=True)
        if score > best:
            best,bad=score,0
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            bad+=1
            if bad>=args.patience: break

    model.load_state_dict(state)
    truth,pred=evaluate(model,tl,device)
    cm=confusion_matrix(truth,pred,labels=list(range(5)))
    metrics={'accuracy':float(accuracy_score(truth,pred)), 'balanced_accuracy':float(balanced_accuracy_score(truth,pred)),
             'macro_f1':float(f1_score(truth,pred,average='macro',zero_division=0)), 'confusion_matrix':cm.tolist(),
             'classes':CLASSES,'test_windows':len(yt),'history':history,
             'note':'Only fully labeled windows; not online gameplay performance.'}
    manifest={'train':tr,'val':va,'test':te,'subjects':{'train':sorted(train_s),'val':sorted(val_s),'test':sorted(test_s)}}
    args.results.mkdir(parents=True,exist_ok=True); args.model.parent.mkdir(parents=True,exist_ok=True)
    (args.results/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    (args.results/'split.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (args.results/'classification_report.txt').write_text(classification_report(truth,pred,labels=list(range(5)),target_names=CLASSES,zero_division=0),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(cm,display_labels=CLASSES).plot(xticks_rotation=45)
    plt.tight_layout(); plt.savefig(args.results/'confusion_matrix.png',dpi=150); plt.close()
    torch.save({'format': 2,'state_dict':state,'channels':channels,'classes':CLASSES,'fs':FS,'window':WINDOW,'hop':HOP,
                'preprocess':'bp7-30-car-window-global-v2','manifest':manifest},args.model)
    print('Saved',args.model, 'test metrics:', {k:metrics[k] for k in ('accuracy','balanced_accuracy','macro_f1')},flush=True)

if __name__=='__main__':
    main()
