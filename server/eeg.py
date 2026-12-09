from pathlib import Path
import re
import numpy as np
import torch
from torch import nn
from scipy.signal import butter, sosfiltfilt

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
            raise ValueError(f'Expected {FS} Hz, got {raw.info["sfreq"]}; resampling not implemented')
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


SOS = butter(4, [7, 30], btype='bandpass', fs=FS, output='sos')

def preprocess(x):
    x = np.asarray(x, dtype=np.float32)

    if x.shape[-2:] != (64, WINDOW) or not np.isfinite(x).all():
        raise ValueError('Expected finite EEG of shape (...,64,320)')

    x = sosfiltfilt(SOS, x, axis=-1)
    x = x - x.mean(axis=-2, keepdims=True)
    x = x - x.mean(axis=-1, keepdims=True)
    x = x / np.maximum(
        x.std(axis=(-2, -1), keepdims=True), 0.1
    )

    return x.astype(np.float32)


class EEGNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(
                1, 16, (1, 63),
                padding=(0, 31),
                bias=False
            ),
            nn.BatchNorm2d(16),
            nn.Conv2d(
                16, 32, (64, 1),
                groups=16,
                bias=False
            ),
            nn.BatchNorm2d(32)
        )

        self.dropout = nn.Dropout(.35)
        self.head = nn.Linear(32, len(CLASSES))

    def forward(self, x):
        x = self.features(x.unsqueeze(1))
        x = torch.log(x.var(dim=-1, unbiased=False) + 1e-6)
        x = x.flatten(1)
        x = self.dropout(x)

        return self.head(x)


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if (checkpoint.get('format') != 2 or checkpoint.get('classes') != CLASSES
            or checkpoint.get('fs') != FS or checkpoint.get('window') != WINDOW
            or checkpoint.get('hop') != HOP or checkpoint.get('preprocess') != 'bp7-30-car-window-global-v2'
            or len(checkpoint.get('channels', [])) != 64
            or len(set(checkpoint['channels'])) != 64):
        raise ValueError('Incompatible model checkpoint; train with this project')
    model = EEGNet()
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def predict(model, window):
    x = torch.from_numpy(preprocess(window)[None])
    p = model(x).softmax(dim=1)[0].numpy()
    if not np.isfinite(p).all():
        raise ValueError('Non-finite model output')
    return p
