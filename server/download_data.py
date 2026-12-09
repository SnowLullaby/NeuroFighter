import argparse
from pathlib import Path
from urllib.request import urlretrieve
from eeg import RUNS

BASE = 'https://physionet.org/files/eegmmidb/1.0.0/'

def subjects(spec):
    result = set()
    for part in spec.split(','):
        bounds = [int(x) for x in part.split('-')]
        if len(bounds) == 1:
            result.add(bounds[0])
        elif len(bounds) == 2 and bounds[0] <= bounds[1]:
            result.update(range(bounds[0], bounds[1]+1))
        else:
            raise ValueError(f'Invalid subject range: {part}')
    if not result or min(result)<1 or max(result)>109:
        raise ValueError('Subjects must be in 1..109')
    return sorted(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--subjects', default='1-50')
    p.add_argument('--data', type=Path, default=Path('data'))
    args = p.parse_args()
    for s in subjects(args.subjects):
        folder = args.data / f'S{s:03d}'
        folder.mkdir(parents=True, exist_ok=True)
        for r in RUNS:
            path = folder / f'S{s:03d}R{r:02d}.edf'
            if path.exists() and path.stat().st_size > 10000:
                continue
            print('Download', path, flush=True)
            tmp = path.with_suffix('.part')
            urlretrieve(BASE + f'S{s:03d}/' + path.name, tmp)
            if tmp.stat().st_size < 10000 or tmp.read_bytes()[:8] != b'0       ':
                raise ValueError('Not a valid EDF file')
            tmp.replace(path)


if __name__ == '__main__':
    main()
