"""
Who and when: the list of recordings, data/recordings.csv, filled in during the acquisition.

One row per recording:

    recording     the recording name (= the .npz file name without .npz)
    participant   participant code (better a code, e.g. P01, than a name)
    session       session number: 1, 2, 3 ... (pre and post training can be on the same day)
    task          finger_tapping, boading_balls, shirt, coins, pegs, jar, pencil_flip, chopsticks, bolt
    hand          R, L, or both (both hands in the same recording, one after the other or together)
    trial         trial number within the session: 1, 2, 3 ...
    condition     free text, e.g. pre / post / trained hand
    notes         free text, e.g. "dropped a coin", "restarted"
    exclude       1 = leave this recording out of the results

A recording that is not in this list gets participant, task and trial from its name
<date>_<time>_<participant>_<task>[_<number>] (e.g. 2026-11-10_112048_louis_finertapping_01 or
2026-11-24_160633_eric_chopsticks), and no session.

    from analysis import recordings
    tr = recordings.load('eric_jar')   # load a recording (name or a part of it that only it has)
    recordings.table()          # data/recordings.csv as a table
    recordings.info(tr.name)    # who and when for one recording
"""
import re
from pathlib import Path

import pandas as pd

import dtx_kitchen as dk

COLUMNS = ['recording', 'participant', 'session', 'task', 'hand', 'trial', 'condition', 'notes', 'exclude']
NAME = re.compile(r'^(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{6})_(?P<participant>[^_]+)_(?P<task>.+?)(?:_(?P<trial>\d+))?$')
SOURCE_DIR = Path(__file__).resolve().parents[2] / 'dtx-kitchen' / 'data'   # where recordings are downloaded + ATHENA


def load(name):
    """Load a recording (its name, or a part of it that only it has), like dk.load_trial, with two differences:
    - the files are always read again, so after a new ATHENA run the notebook gets the new 3D (no kernel restart);
    - a recording processed by ATHENA in ../dtx-kitchen/data but not yet in data/ is first linked into data/."""
    try:
        return dk.load_trial(name, reload=True)
    except ValueError as err:
        if '": 0 matching' not in str(err):
            raise                                   # e.g. several recordings match: use a longer part of the name
    data_dir = Path(dk.settings.data_dir)
    hits = sorted(d for d in SOURCE_DIR.iterdir() if d.is_dir() and name.lower() in d.name.lower()) \
        if SOURCE_DIR.is_dir() else []
    if len(hits) != 1:
        raise ValueError(f'"{name}": no recording with this name in {data_dir}, and {len(hits)} in {SOURCE_DIR}'
                         + (': ' + ', '.join(d.name for d in hits) + ' (use a longer part of the name)' if hits else ''))
    rec = hits[0]
    if not any((rec / 'athena' / 'landmarks').glob('*/*_3Dlandmarks.npy')):
        raise ValueError(f'{rec.name} is not processed by ATHENA yet. In the dtx-kitchen folder run:\n'
                         f'    python scripts/athena_analysis.py data/{rec.name}')
    (data_dir / rec.name).symlink_to(rec)
    print(f'new recording: linked data/{rec.name} -> {rec}')
    return dk.load_trial(name, reload=True)


def table(path=None):
    """data/recordings.csv (in dk.settings.data_dir) as a table; empty if the file does not exist."""
    path = Path(path or Path(dk.settings.data_dir) / 'recordings.csv')
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={'recording': str, 'participant': str, 'task': str, 'hand': str})


def _from_name(name):
    m = NAME.match(name)
    if not m:
        return dict(participant=None, date=None, time=None, task=None, trial=None)
    d = m.groupdict()
    t = d['time']
    return dict(participant=d['participant'], date=d['date'], time=f'{t[:2]}:{t[2:4]}:{t[4:]}', task=d['task'],
                trial=int(d['trial']) if d['trial'] else None)


def info(name, path=None):
    """participant, session, date, time, task, trial and condition of a recording: from data/recordings.csv, or
    from its name if it is not listed there (date and time always come from the name)."""
    n = _from_name(name)
    t = table(path)
    row = t[t.recording == name]
    if row.empty:
        return dict(participant=n['participant'], session=None, date=n['date'], time=n['time'], task=n['task'],
                    trial=n['trial'], condition=None)
    r = row.iloc[0]
    return dict(participant=r.participant, session=r.session, date=n['date'], time=n['time'], task=r.task,
                trial=r.trial, condition=r.condition)
