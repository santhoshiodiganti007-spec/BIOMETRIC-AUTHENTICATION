"""Verified UEBA TSV adapter: no identity, key value, URL or DOM fields in inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import requests
import numpy as np
import pandas as pd

URL = 'https://data.mendeley.com/public-files/datasets/f78jsh6zp9/files/0dbd92d2-5dd1-4843-973d-a3045386db49/file_downloaded'
SHA = '54e8d9965b2f716cd676a5fbd5ad61d35710a88ec7d7d2252ae7926e80c45953'
KEY_NAMES = ['hold_seconds', 'press_interval_seconds', 'flight_seconds', 'release_interval_seconds']
MOUSE_NAMES = ['interval_seconds', 'delta_x', 'delta_y', 'speed', 'acceleration', 'direction_sin', 'direction_cos', 'button_event']

def download(base):
    path = Path(base) / 'data/raw/EVTRACKTRACK.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix('.part')
        with requests.get(URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with temp.open('wb') as out:
                for chunk in r.iter_content(1024 * 1024):
                    out.write(chunk)
        temp.replace(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA, 'Dataset checksum mismatch'
    return path

def features(frame, length=128):
    """Compute features only inside this window. Negative flight times are valid rollover."""
    pressed, keys, previous = {}, [], None
    mouse, last_mouse = [], None
    for r in frame.itertuples():
        t = r.time
        if r.event == 'keydown':
            pressed.setdefault(r.key, t)
        elif r.event == 'keyup' and r.key in pressed:
            down = pressed.pop(r.key)
            hold = t - down
            if 0 <= hold <= 5:
                row = [hold, 0, 0, 0] if previous is None else [hold, down-previous[0], down-previous[1], t-previous[1]]
                keys.append(row)
                previous = (down, t)
        elif r.event in {'mousemove', 'mousedown', 'mouseup'} and np.isfinite(r.xpos) and np.isfinite(r.ypos):
            if last_mouse is not None:
                dt = t - last_mouse[0]
                if dt > 0:
                    dx, dy = r.xpos-last_mouse[1], r.ypos-last_mouse[2]
                    speed = np.hypot(dx, dy) / dt
                    angle = np.arctan2(dy, dx)
                    mouse.append([dt, dx, dy, speed, (speed-last_mouse[3])/dt,
                                  np.sin(angle), np.cos(angle), float(r.event != 'mousemove')])
                else:
                    speed = last_mouse[3]
            else:
                speed = 0
            last_mouse = (t, r.xpos, r.ypos, speed)
    def pack(rows, width):
        x, mask = np.zeros((length, width), np.float32), np.zeros(length, bool)
        # Fixed deterministic event sampling; report counts before sampling in audit.
        if rows:
            a = np.asarray(rows, np.float32)
            if len(a) > length:
                a = a[np.linspace(0, len(a)-1, length).astype(int)]
            x[:len(a)] = a
            mask[:len(a)] = True
        return x, mask
    k, km = pack(keys, 4)
    m, mm = pack(mouse, 8)
    return k, m, km, mm

def prepare(base, seconds=30, seed=42):
    base = Path(base)
    target = base / 'data/processed'
    target.mkdir(parents=True, exist_ok=True)
    if (target / 'windows.npz').exists():
        manifest = json.loads((target / 'manifest.json').read_text())
        assert manifest['seconds'] == seconds and manifest['split_seed'] == seed, 'Use a new BASE for a different protocol.'
        print('Reusing immutable processed split:', target)
        return
    raw = pd.read_csv(download(base), sep='\t')
    assert set(['timestamp','user','session_id','event','key','xpos','ypos']) <= set(raw)
    raw = raw[raw.user.ne('Alluserspreauth')].copy()
    dates = pd.to_datetime(raw.timestamp, errors='raise')
    raw['time'] = (dates - pd.Timestamp('1970-01-01')).dt.total_seconds()
    for col in ['xpos', 'ypos']:
        raw[col] = pd.to_numeric(raw[col], errors='coerce')
    records = []
    for (user, session), frame in raw.groupby(['user','session_id']):
        frame = frame.sort_values('time', kind='stable').copy()
        frame['window'] = ((frame.time - frame.time.min()) // seconds).astype(int)
        for window, events in frame.groupby('window'):
            k, m, km, mm = features(events)
            # Retain natural missing modalities for training; paired cohort used for evaluation.
            if km.sum() >= 4 or mm.sum() >= 4:
                if km.sum() < 4:
                    k[:], km[:] = 0, False
                if mm.sum() < 4:
                    m[:], mm[:] = 0, False
                records.append((str(user), str(session), float(events.time.min()), k,m,km,mm))
    users = []
    for user in sorted({r[0] for r in records}):
        rr = [r for r in records if r[0] == user and r[5].any() and r[6].any()]
        sessions = sorted({r[1] for r in rr}, key=lambda s: min(r[2] for r in rr if r[1] == s))
        if len(sessions) >= 3:
            users.append(user)
    if len(users) < 7:
        raise ValueError(f'Only {len(users)} eligible users. Inspect audit or preregister a smaller enrollment count/new window size; do not silently change protocol.')
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    split = {'train': users[:-4], 'validation': users[-4:-2], 'test': users[-2:]}
    records = [r for r in records if r[0] in users]
    records.sort(key=lambda r: (r[0], r[2]))
    out = {name: np.stack([r[i] for r in records]) for name, i in [('key',3),('mouse',4),('key_mask',5),('mouse_mask',6)]}
    out.update(user=np.array([r[0] for r in records]), session=np.array([r[1] for r in records]), time=np.array([r[2] for r in records]))
    # Train-only scaling, padded values stay zero. Signed log handles heavy-tailed timings/speeds.
    scaling = {}
    training = np.isin(out['user'], split['train'])
    for modality in ['key','mouse']:
        x, mask = out[modality], out[modality+'_mask']
        x = np.sign(x) * np.log1p(np.abs(x))
        values = x[training][mask[training]]
        mean, std = values.mean(0), values.std(0).clip(.001)
        out[modality] = np.where(mask[...,None], ((x-mean)/std).clip(-8,8), 0).astype(np.float32)
        scaling[modality] = {'mean':mean.tolist(),'std':std.tolist()}
    np.savez_compressed(target/'windows.npz', **out)
    manifest = dict(dataset='UEBA f78jsh6zp9 v1', sha256=SHA, seconds=seconds, split_seed=seed,
        split=split, scaling=scaling, total_windows=len(records), enrollment='First eligible paired session; query only other sessions',
        eligible_users=users, key_features=KEY_NAMES, mouse_features=MOUSE_NAMES,
        limitation='Two held-out users per validation/test split; single small webchat dataset. No population-wide claim.')
    (target/'manifest.json').write_text(json.dumps(manifest, indent=2))
    pd.DataFrame({'user':out['user'],'session':out['session']}).groupby('user').agg(windows=('session','size'),sessions=('session','nunique')).to_csv(target/'audit.csv')
    print(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='.')
    p.add_argument('--seconds', type=int, default=30)
    args = p.parse_args()
    prepare(args.base, args.seconds)
