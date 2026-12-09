from pathlib import Path
import re
import numpy as np
import torch
from scipy.signal import resample_poly

FS = 160
WINDOW = 320
HOP = 80
CHUNK = 16
CLASSES = ['REST', 'LEFT_HAND', 'RIGHT_HAND', 'BOTH_HANDS', 'BOTH_FEET']
RUNS = (4, 6, 8, 10, 12, 14)

def normalize_name(name):
    return str(name).strip().rstrip('.').casefold()


def open_edf(path, expected=None):
    import mne
    raw = mne.io.read_raw_edf(str(path), preload=False, verbose='ERROR')
    try:
        names = [normalize_name(n) for n in raw.ch_names]
        if abs(raw.info['sfreq'] - FS) > 1e-6:
            if abs(raw.info['sfreq'] - 128) > 1e-6:
                raise ValueError(f'Unsupported sampling frequency: {raw.info["sfreq"]}')
        if len(names) != 64 or len(set(names)) != 64:
            raise ValueError('Expected 64 unique EEG channels')
        expected = names if expected is None else list(expected)
        if set(names) != set(expected) or len(expected) != 64:
            raise ValueError('EEG channels do not match model metadata')
        return raw, expected, [names.index(n) for n in expected]
    except Exception:
        raw.close()
        raise


def recording_id(path):
    m = re.fullmatch(r'S(\d{3})R(\d{2})\.edf', Path(path).name, re.I)
    if not m:
        raise ValueError('Expected filename SxxxRyy.edf')
    return tuple(map(int, m.groups()))


def class_id(run, label):
    if run not in RUNS:
        raise ValueError('Only motor imagery runs are supported')
    return {'T0': 0, 'T1': 1 if run in (4,8,12) else 3,
            'T2': 2 if run in (4,8,12) else 4}.get(label, -1)


CALIBRATION = 3 * FS
MOTOR_CHANNELS = ('fc3', 'fc1', 'fcz', 'fc2', 'fc4', 'c5', 'c3', 'c1',
                  'cz', 'c2', 'c4', 'c6', 'cp3', 'cp1', 'cpz', 'cp2', 'cp4')
BANDS = ((8, 13), (13, 20), (20, 30), (8, 30))
MODES = ('raw', 'rest', 'ea')
PREPROCESS = 'rest3-spatial-lda-v7'
NODES = (((0,), (1, 2, 3, 4)), ((1, 2), (3, 4)),
         ((1,), (2,)), ((3,), (4,)))
HANN = np.hanning(WINDOW).astype(np.float32)
FREQ = np.fft.rfftfreq(WINDOW, 1 / FS)
MASKS = [(FREQ >= lo) & (FREQ < hi) for lo, hi in BANDS]


def motor_indices(channels):
    return [channels.index(name) for name in MOTOR_CHANNELS]


def sample_count(raw):
    return int(raw.n_times * FS / raw.info['sfreq'])


def native_bounds(start, stop, sfreq):
    return round(start * sfreq / FS), round(stop * sfreq / FS)


def to_160(data, sfreq):
    data = np.asarray(data, dtype=np.float32)
    return resample_poly(data, 5, 4, axis=-1) if sfreq == 128 else data


def read_segment(raw, picks, start, stop):
    sfreq = raw.info['sfreq']
    a, b = native_bounds(start, stop, sfreq)
    return to_160(raw.get_data(picks=picks, start=a, stop=b) * 1e6, sfreq)


def covariances(windows, indices):
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    if x.shape[1:] != (64, WINDOW) or not np.isfinite(x).all():
        raise ValueError('Invalid EEG window')
    x = x[:, indices] - x.mean(axis=1, keepdims=True)
    x -= x.mean(axis=-1, keepdims=True)
    spectrum = np.fft.rfft(x * HANN, axis=-1)
    result = []
    for mask in MASKS:
        band = spectrum[..., mask]
        result.append((band @ band.conj().swapaxes(-1, -2)).real)
    return (np.stack(result, axis=1) / (FS * np.sum(HANN ** 2))).astype(np.float32)


def calibrate(rest, indices):
    if rest.shape != (64, CALIBRATION):
        raise ValueError('Expected exactly 3 seconds of initial rest')
    windows = np.stack([rest[:, s:s + WINDOW]
                        for s in range(0, CALIBRATION - WINDOW + 1, HOP)])
    baseline = covariances(windows, indices).mean(axis=0)
    scale = np.maximum(np.trace(baseline, axis1=-2, axis2=-1) / len(indices), 1e-8)
    if not np.isfinite(baseline).all() or np.any(scale <= 1e-8):
        raise ValueError('Invalid rest calibration')
    baseline = 0.8 * baseline + 0.2 * scale[:, None, None] * np.eye(len(indices))
    values, vectors = np.linalg.eigh(baseline)
    whitening = (vectors * (1 / np.sqrt(np.maximum(values, 1e-8)))[:, None, :]) @ vectors.swapaxes(-1, -2)
    return baseline.astype(np.float32), whitening.astype(np.float32)


def align(cov, whitening):
    return whitening @ cov @ whitening.swapaxes(-1, -2)


def csp_features(cov, filters, baseline=None):
    power = np.einsum('bik,nbij,bjk->nbk', filters, cov, filters, optimize=True)
    result = np.log(np.maximum(power, 1e-8))
    if baseline is not None:
        rest_power = np.einsum('bik,nbij,bjk->nbk', filters, baseline, filters, optimize=True)
        result -= np.log(np.maximum(rest_power, 1e-8))
    return result.reshape(len(cov), -1)


def probabilities(nodes, cov, baseline=None):
    outputs = []
    for filters, weights, bias in nodes:
        x = csp_features(cov, filters, baseline)
        score = np.clip(x @ weights + bias, -60, 60)
        outputs.append(1 / (1 + np.exp(-score)))
    active, bilateral, right, feet = outputs
    return np.column_stack((1 - active,
        active * (1 - bilateral) * (1 - right),
        active * (1 - bilateral) * right,
        active * bilateral * (1 - feet), active * bilateral * feet))


def logcov_features(cov):
    n = cov.shape[-1]
    rows, cols = np.triu_indices(n)
    result = []
    for start in range(0, len(cov), 512):
        c = cov[start:start + 512]
        scale = np.maximum(np.trace(c, axis1=-2, axis2=-1) / n, 1e-8)
        stable = 0.9 * c + 0.1 * scale[..., None, None] * np.eye(n, dtype=np.float32)
        values, vectors = np.linalg.eigh(stable)
        log = (vectors * np.log(np.maximum(values, 1e-8))[..., None, :]) @ vectors.swapaxes(-1, -2)
        features = log[..., rows, cols]
        features[..., rows != cols] *= np.sqrt(2)
        result.append(features.reshape(len(c), -1))
    return np.concatenate(result)


def direct_probabilities(weights, bias, cov):
    scores = logcov_features(cov) @ weights.T + bias
    scores -= scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    return p / p.sum(axis=1, keepdims=True)


def load_model(path):
    meta = torch.load(path, map_location='cpu', weights_only=True)
    if ((meta.get('format'), meta.get('preprocess')) not in ((6, 'rest3-spatial-lda-v6'), (7, PREPROCESS))
            or meta.get('classes') != CLASSES or meta.get('fs') != FS
            or meta.get('window') != WINDOW or meta.get('hop') != HOP
            or meta.get('calibration') != CALIBRATION or meta.get('mode') not in MODES
            or len(meta.get('channels', [])) != 64
            or meta.get('kind') not in ('csp', 'logcov')):
        raise ValueError('Incompatible model: run the new train.bat')
    if meta['kind'] == 'csp':
        nodes = [tuple(n[k].numpy() for k in ('filters', 'weights', 'bias')) for n in meta['nodes']]
        if len(nodes) != 4:
            raise ValueError('Expected four CSP nodes')
    else:
        nodes = tuple(meta[k].numpy() for k in ('weights', 'bias'))
    bands = tuple(meta.get('bands', [0, 1, 2]))
    if not bands or any(b not in range(len(BANDS)) for b in bands):
        raise ValueError('Invalid frequency bands')
    return (motor_indices(meta['channels']), meta['mode'], meta['kind'], nodes, bands), meta


def predict(model, window, calibration):
    indices, mode, kind, nodes, bands = model
    baseline, whitening = calibration
    cov = covariances(window, indices)
    if mode == 'ea':
        cov = align(cov, whitening)
    cov = cov[:, bands]
    if kind == 'logcov':
        return direct_probabilities(*nodes, cov)[0]
    reference = baseline[list(bands)][None] if mode == 'rest' else None
    return probabilities(nodes, cov, reference)[0]
