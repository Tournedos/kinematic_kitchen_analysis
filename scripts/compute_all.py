"""
Compute the results of all the recordings listed in data/recordings.csv:

    results/<task>.csv    one row per trial and hand, all participants and sessions

Run from the project folder:

    conda activate athena
    python scripts/compute_all.py                    # all tasks
    python scripts/compute_all.py finger_tapping     # one task

Recordings with exclude = 1 are skipped. Tasks without code yet are reported and skipped.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

import dtx_kitchen as dk
from analysis import bolt, boxes, chopsticks, recordings, tapping

dk.settings.data_dir = ROOT / 'data'
dk.settings.export_dir = ROOT / 'outputs'


def finger_tapping(tr, rec):
    hands = (rec.hand,) if rec.hand in ('R', 'L') else ('R', 'L')
    return tapping.summary(tapping.detect_taps(tr, hands=hands))


def chopsticks_task(tr, rec):
    hand = rec.hand if rec.hand in ('R', 'L') else 'R'
    bx = boxes.find(tr, dk.settings.data_dir / tr.name)          # needs the recording folder (videos, calibration)
    return chopsticks.summary(tr, chopsticks.detect_deliveries(tr, bx, hand=hand))


def bolt_task(tr, rec):
    hands = (rec.hand,) if rec.hand in ('R', 'L') else ('R', 'L')
    return bolt.summary(tr, bolt.detect_strokes(tr, hands=hands))


TASKS = {                      # task (as written in recordings.csv) -> function returning its result rows
    'finger_tapping': finger_tapping,
    'chopsticks': chopsticks_task,
    'bolt': bolt_task,
}


def main(tasks=None):
    recs = recordings.table()
    if recs.empty:
        sys.exit(f'no recordings listed in {dk.settings.data_dir / "recordings.csv"}')
    recs = recs[recs.exclude != 1]
    for task in tasks or sorted(recs.task.dropna().unique()):
        if task not in TASKS:
            print(f'{task}: no code yet, skipped ({(recs.task == task).sum()} recordings)')
            continue
        rows = []
        for _, rec in recs[recs.task == task].iterrows():
            rows.append(TASKS[task](dk.load_trial(rec.recording), rec))
            print(f'{task}: {rec.recording}')
        if rows:
            out = ROOT / 'results' / f'{task}.csv'
            out.parent.mkdir(exist_ok=True)
            res = pd.concat(rows, ignore_index=True)
            res.to_csv(out, index=False)
            print(f'-> {out.relative_to(ROOT)}  ({len(res)} rows)')


if __name__ == '__main__':
    main(sys.argv[1:])
