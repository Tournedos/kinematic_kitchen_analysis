# kinematic_kitchen_analysis

Analysis of the 3D kinematics recorded in the DTX Kitchen. It works on recordings already processed by the
[dtx-kitchen](https://github.com/Krakauer-Lab/dtx-kitchen) pipeline (ATHENA), and loads them with its
`dtx_kitchen` library.

## Setup

Use the same conda environment as dtx-kitchen (it already contains `dtx_kitchen` and Jupyter):

```bash
conda activate athena
```

Notebooks: kernel **Python (athena)**.

## Data

The analysis reads one `.npz` file per recording from `data/` (not in git). There are two ways to fill it, and
both give the same files:

- **you received processed recordings**: copy the `.npz` files into `data/`;
- **you ran the pipeline yourself**: from the `dtx-kitchen` folder,
  ```bash
  python scripts/athena_analysis.py data                              # process the recordings (if not done yet)
  python scripts/collect_3d.py --out ../kinematic_kitchen_analysis/data
  ```

**Recording folders (videos)**: needed only for the check videos. Do not copy them (several GB each): the folders
stay in `dtx-kitchen/data`, and `data/` here gets a link (shortcut) to each one. From the `dtx-kitchen` folder:
```bash
ln -s "$PWD"/data/<recording> ../kinematic_kitchen_analysis/data/      # deleting the link does not delete the folder
```
The notebooks make this link by themselves (`recordings.load`) when a recording processed by ATHENA in
`dtx-kitchen/data` is not in `data/` yet.

**List of recordings**, `data/recordings.csv`, filled in during the acquisition (one row per recording). It says who
and when, which the recording name alone cannot (typos, pre and post training on the same day ...):

| column | content |
|---|---|
| `recording` | recording name (the .npz file name without .npz) |
| `participant` | participant code (better a code, e.g. P01, than a name) |
| `session` | session number: 1, 2, 3 ... |
| `task` | `finger_tapping`, `boading_balls`, `shirt`, `coins`, `pegs`, `jar`, `pencil_flip`, `chopsticks`, `bolt` |
| `hand` | `R`, `L`, or `both` (both hands in the same recording) |
| `trial` | trial number within the session: 1, 2, 3 ... |
| `condition` | free text, e.g. pre / post / trained hand |
| `notes` | free text, e.g. "dropped a coin" |
| `exclude` | 1 = leave this recording out of the results |

## Results of all recordings

```bash
python scripts/compute_all.py          # -> results/<task>.csv, one row per trial and hand (not in git)
```

It runs the analysis of every recording listed in `data/recordings.csv` (except `exclude` = 1). Tasks without code
yet are skipped. So far: `finger_tapping`, `chopsticks`, `bolt`.

## Code and notebooks

The calculations are in `analysis/` (plain Python, so they can run on many recordings at once); the notebooks call
them on one recording and show the results for a visual check.

| file | content |
|---|---|
| `analysis/tapping.py` | finger tapping: detection of the thumb–fingertip taps, tapping measures, plots |
| `analysis/bolt.py` | bolt (screw and unscrew a nut with one hand): task of each hand (screw taken → put down), turning strokes, posture groups (exploration), measures per hand |
| `analysis/boxes.py` | where the coloured boxes are on the table, found in the images of all cameras (centre and circle around each box, at the start and the end of the recording). Needs the recording folder |
| `analysis/chopsticks.py` | chopsticks: from the index fingertip and the boxes, the deliveries (each object brought to the blue box), the 4 phases of each object (reach, grasp, transport, release), task start and end, measures per object and per recording, flags |
| `analysis/hands.py` | hand quantities shared by all tasks: palm position and speed (and the speed of any point), overview plot, when the left hand takes over from the right one (`switch_time`) |
| `analysis/video.py` | videos to check by eye: one camera (or several, one under the other) with the 3D skeleton projected on it + signals scrolling with time (any task) or the detected taps (finger tapping); one video with each hand in turn, zoomed on it (`render_hands`, `render_taps_hands`). Needs the recording folder with the `Take_*.mkv` videos, not only the .npz |
| `analysis/recordings.py` | loading a recording by (a part of) its name, always fresh from disk, linking a new one into `data/` if needed (`load`); who and when: reads `data/recordings.csv` (or, for a recording not listed, the name `<date>_<time>_<participant>_<task>_<number>`) |
| `scripts/compute_all.py` | results of all recordings -> `results/<task>.csv` |
| `notebooks/01_check_data.ipynb` | check one recording (chosen at the top) before any analysis: tensor shape and ranges, bone lengths, skeleton, final vs raw positions, interactive viewer |
| `notebooks/02_finger_tapping.ipynb` | finger tapping, any recording (change only `RECORDING`): detected taps (visual check), table of the taps, measures, tap-by-tap trends, check video (one video: right hand zoomed, then left hand), end result kept for the session (what goes into `results/finger_tapping.csv`) |
| `notebooks/03_chopsticks.ipynb` | chopsticks, any recording: boxes found in the images, deliveries and phases found automatically (every step explained), video with the labels to check them, measures, end result kept (what goes into `results/chopsticks.csv`) |
| `notebooks/04_bolt.ipynb` | bolt, any recording: task of each hand found automatically, turning strokes, posture groups, video of each hand to check them and to note the screwing positions, measures, end result kept (what goes into `results/bolt.csv`) |
| `notebooks/05_jar.ipynb` | jar, any recording (change only `RECORDING`; first, simple version): the hands over time, which hands do the task and when, one video (each hand in turn) to look at the task. No detection or measures yet |
