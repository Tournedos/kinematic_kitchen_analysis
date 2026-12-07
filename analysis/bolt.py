"""
Bolt: with one hand only, screw the nut down to the end of the screw (until it is stuck), then unscrew it back to
the end of the screw. Right hand first, then left hand, in the same recording; the other hand stays still on the
table. The screw is held in the same hand that turns the nut.

What is used: the 3D hands from ATHENA. The screw and the nut are not tracked (too small).

Task of each hand (start, end)
    Pinch on the table: the thumb or index fingertip within `table_mm` of the table, and the thumb and index
    fingertips closer than `pinch_mm` to each other (a hand resting on the table is flat and open).
    start  the first pinch on the table of this hand: it takes the screw
    end    the last pinch on the table of this hand: it puts the screw down
    Between the two, the hand may touch the table again (e.g. to rest): this does not cut the task.
    Holding = from the end of the first pinch on the table (screw picked up) to the start of the last one (screw
    put down): the strokes are counted only then, not while the fingers grab or release the screw.

Turning strokes
    The thumb rolls the nut against the index: the thumb-index distance opens and closes once per stroke.
    A **stroke** = a peak of the thumb-index distance while holding, at least `stroke_mm` above the lows around
    it, and at least `min_stroke_s` after the previous one.
    **Turning** = strokes that follow each other closely (at most `max_gap_s` apart, at least `min_run` strokes in
    a row): the time from the first to the last stroke of such a run. The rest of the task is pauses, regrips,
    slow turning.

Posture (exploration, not a measure yet)
    The posture of the hand = the positions of its 20 finger points in the hand's own frame (origin the wrist,
    axes from the knuckles), so it does not depend on where the hand is or how it is turned; smoothed over
    `posture_smooth_s`. During the task of each hand, the postures are split into **2 groups** (k-means):
    A = the group of the hand when it starts turning (first turning run), B = the other. To compare by eye, on
    the video, with the 2 screwing positions (a lot / little space left on the screw).

    from analysis import bolt
    found = bolt.detect_strokes(tr)          # one row per stroke, both hands; tasks and postures in found.attrs
    bolt.tasks(found)                        # start, end and time of the task of each hand
    bolt.plot_tasks(tr, found)               # visual check of the start and end
    bolt.plot_hand(tr, found, 'R')           # strokes, turning, posture groups of one hand
    bolt.summary(tr, found)                  # the measures, one row per hand
"""
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from dtx_kitchen.quality import CLASS_CODE

from . import recordings
from .hands import HAND_COLOR, HAND_NAME, speed as hand_speed
from .tapping import _cv

DEFAULTS = dict(
    table_mm=20.0,             # pinch on the table: thumb or index fingertip lower than this [mm]
    pinch_mm=50.0,             # ... and thumb and index fingertips closer than this [mm]
    stroke_mm=5.0,             # a stroke opens the thumb-index distance by at least this much [mm]
    min_stroke_s=0.15,         # two strokes at least this far apart [s]
    max_gap_s=0.6,             # turning: strokes at most this far apart ...
    min_run=3,                 # ... at least this many in a row
    posture_smooth_s=0.5,      # posture: moving average over this time [s]
)
COLUMNS = ['recording', 'hand', 'stroke', 't_s', 'interval_s', 'opening_mm', 'turning', 'posture', 'frame']
POSTURE_COLOR = {'A': '#2ca02c', 'B': '#9467bd'}
RELIABLE = CLASS_CODE['reliable']
HAND_FIRST = {'R': 33, 'L': 54}     # index of the wrist of each hand in the 75 landmarks


def thumb_index(tr, hand='R'):
    """(frames,) distance between the thumb tip and the index tip [mm]."""
    return np.linalg.norm(tr.xyz(f'{hand}_thumb_tip') - tr.xyz(f'{hand}_index_tip'), axis=1)


def fingertip_height(tr, hand='R'):
    """(frames,) height of the lower of the thumb and index fingertips [mm]."""
    return np.minimum(tr.xyz(f'{hand}_thumb_tip')[:, 2], tr.xyz(f'{hand}_index_tip')[:, 2])


# ---------------------------------------------------------------------------------------------- task
def _pinch_on_table(tr, hand, p):
    return (fingertip_height(tr, hand) < p['table_mm']) & (thumb_index(tr, hand) < p['pinch_mm'])


def _task(tr, hand, p):
    """(start, end, holding start, holding end) frames of the task of this hand (ends excluded), or None."""
    edges = np.flatnonzero(np.diff(np.r_[0, _pinch_on_table(tr, hand, p).astype(int), 0]))
    if not len(edges):
        return None
    starts, ends = edges[::2], edges[1::2]                          # each pinch on the table: [start, end)
    return int(starts[0]), int(ends[-1]), int(ends[0]), int(max(starts[-1], ends[0]))


# ---------------------------------------------------------------------------------------------- posture
def _hand_frame(tr, hand):
    """(frames, 20, 3) the 20 finger points in the hand's own frame: origin the wrist, x towards the middle
    knuckle, z out of the back of the hand (the same for both hands), y the third axis [mm]."""
    a = HAND_FIRST[hand]
    H = tr.d3[:, a:a + 21]
    o = H[:, 0]
    x = H[:, 9] - o
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    z = np.cross(H[:, 5] - o, H[:, 17] - o) * (1 if hand == 'R' else -1)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    y = np.cross(z, x)
    axes = np.stack([x, y, z], axis=1)                                # (frames, 3 axes, 3)
    return np.einsum('fij,fkj->fki', axes, H[:, 1:] - o[:, None])


def _posture(tr, hand, f0, f1, first, p):
    """Posture group ('A'/'B') and main posture change (1st principal component) for frames f0:f1. A = the group
    at frame `first` (the start of the first turning run)."""
    F = _hand_frame(tr, hand)[f0:f1].reshape(f1 - f0, -1)
    F = uniform_filter1d(F, max(1, int(round(p['posture_smooth_s'] * tr.fps))), axis=0, mode='nearest')
    F = F - F.mean(axis=0)
    _, _, Vt = np.linalg.svd(F, full_matrices=False)
    pcs = F @ Vt[:3].T
    _, lab = kmeans2(pcs, 2, minit='++', seed=0)
    group = np.where(lab == lab[first - f0], 'A', 'B')              # A = the posture when turning starts
    return group, pcs[:, 0]


# ---------------------------------------------------------------------------------------------- strokes
def detect_strokes(tr, hands=('R', 'L'), **params):
    """One row per turning stroke, both hands:

        stroke        1, 2, 3 ... per hand
        t_s, frame    moment of the stroke (the thumb-index distance is the widest)
        interval_s    time since the previous stroke of this hand [s]
        opening_mm    how much the thumb-index distance opens at this stroke [mm]
        turning       True if the stroke is part of a turning run (see the module description)
        posture       posture group of the hand at that moment ('A' or 'B')

    found.attrs: 'params', 'tasks' {hand: (start, end, holding start, holding end) frames or None}, 'posture'
    {hand: (frames,) 'A'/'B'
    ('' outside the task)}, 'posture_pc1' {hand: (frames,) main posture change (NaN outside the task)},
    'turning' {hand: (frames,) True while turning}.
    params: any of DEFAULTS, e.g. detect_strokes(tr, stroke_mm=4)."""
    p = {**DEFAULTS, **params}
    rows, tasks, posture, pc1, turning = [], {}, {}, {}, {}
    for hand in hands:
        tasks[hand] = task = _task(tr, hand, p)
        posture[hand] = np.full(tr.n_frames, '', dtype=object)
        pc1[hand] = np.full(tr.n_frames, np.nan)
        turning[hand] = np.zeros(tr.n_frames, bool)
        if task is None:
            continue
        f0, f1, h0, h1 = task
        d = thumb_index(tr, hand)[h0:h1]
        pk, props = find_peaks(d, prominence=p['stroke_mm'], distance=max(1, int(round(p['min_stroke_s'] * tr.fps))))
        frames = h0 + pk
        close = np.diff(frames) <= p['max_gap_s'] * tr.fps                # stroke k and k+1 are close
        in_run = np.zeros(len(frames), bool)
        k = 0
        while k < len(frames):                                          # runs of close strokes
            j = k
            while j < len(close) and close[j]:
                j += 1
            if j - k + 1 >= p['min_run']:
                in_run[k:j + 1] = True
                turning[hand][frames[k]:frames[j] + 1] = True
            k = j + 1
        first = frames[in_run][0] if in_run.any() else h0
        posture[hand][f0:f1], pc1[hand][f0:f1] = _posture(tr, hand, f0, f1, first, p)
        for n, (f, op, run) in enumerate(zip(frames, props['prominences'], in_run), start=1):
            rows.append({'recording': tr.name, 'hand': hand, 'stroke': n, 't_s': f / tr.fps,
                         'interval_s': (f - frames[n - 2]) / tr.fps if n > 1 else np.nan, 'opening_mm': op,
                         'turning': bool(run), 'posture': posture[hand][f], 'frame': int(f)})
    found = pd.DataFrame(rows, columns=COLUMNS)
    found.attrs.update(params=p, hands=tuple(hands), tasks=tasks, posture=posture, posture_pc1=pc1,
                       turning=turning, fps=tr.fps)
    return found


def tasks(found):
    """One row per hand: start_s, end_s, task_s (the time of the task) [s]."""
    fps = found.attrs['fps']
    rows = []
    for hand, task in found.attrs['tasks'].items():
        s, e = (task[0] / fps, task[1] / fps) if task else (np.nan, np.nan)
        rows.append({'hand': hand, 'start_s': s, 'end_s': e, 'task_s': e - s})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- measures
def summary(tr, found):
    """The measures of one recording, one row per hand: what is kept in results/bolt.csv.

    who / when (from data/recordings.csv, or from the recording name: see recordings.info)
        recording, participant, session, date, time, task, trial, condition, hand
    main measure
        task_s              from taking the screw to putting it down [s] (screwing + unscrewing)
    how
        n_strokes           number of turning strokes
        stroke_rate_hz      strokes per second, over the whole task
        turning_interval_s  median time between two strokes while turning [s]: the turning rhythm
        turning_cv_pct      variability of that time [% of the mean]: lower = more regular
        opening_mm          median opening of the thumb-index distance per stroke [mm]
        pct_turning         % of the task time spent turning (runs of strokes)
    what was used (how much to trust the row)
        start_s, end_s
        pct_reliable        % of reliable hand points (21 landmarks) during the task
        to_check            reasons to check this hand on the video (empty = nothing special)
    """
    rows = []
    tk = tasks(found).set_index('hand')
    for hand in found.attrs['hands']:
        g = found[found.hand == hand]
        task = found.attrs['tasks'][hand]
        t0, t1 = tk.start_s[hand], tk.end_s[hand]
        flags = []
        if task is None:
            flags.append('task not found (no pinch on the table)')
            pct_reliable = np.nan
        else:
            a = HAND_FIRST[hand]
            pct_reliable = 100 * float(np.mean(tr.quality.cls[task[0]:task[1], a:a + 21] == RELIABLE))
            if pct_reliable < 85:
                flags.append(f'tracking {pct_reliable:.0f}% reliable')
        run = g[g.turning]
        iv = run.interval_s[run.interval_s <= found.attrs['params']['max_gap_s']]
        task_s = t1 - t0
        rows.append({
            'recording': tr.name, **recordings.info(tr.name), 'hand': hand,
            'task_s': task_s,
            'n_strokes': len(g),
            'stroke_rate_hz': len(g) / task_s if task_s > 0 else np.nan,
            'turning_interval_s': iv.median(),
            'turning_cv_pct': _cv(iv),
            'opening_mm': g.opening_mm.median(),
            'pct_turning': 100 * found.attrs['turning'][hand].sum() / tr.fps / task_s if task_s > 0 else np.nan,
            'start_s': t0, 'end_s': t1, 'pct_reliable': pct_reliable,
            'to_check': '; '.join(flags),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- plots, video
def plot_tasks(tr, found, height=520):
    """Over the whole recording, for each hand: the height of the lower of its thumb and index fingertips (top)
    and the thumb-index distance (bottom), with the limits of a 'pinch on the table' (dashed) and the task of each
    hand (coloured background, from its start to its end)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    p = found.attrs['params']
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=['lower fingertip (thumb or index) height [mm]', 'thumb-index distance [mm]'])
    for hand in found.attrs['hands']:
        for row, y in ((1, fingertip_height(tr, hand)), (2, thumb_index(tr, hand))):
            fig.add_trace(go.Scattergl(x=tr.t, y=y, mode='lines', name=HAND_NAME[hand], legendgroup=hand,
                                       showlegend=row == 1, line=dict(color=HAND_COLOR[hand], width=1.2)),
                          row=row, col=1)
        task = found.attrs['tasks'][hand]
        if task:
            fig.add_vrect(x0=task[0] / tr.fps, x1=task[1] / tr.fps, fillcolor=HAND_COLOR[hand], opacity=0.1,
                          line_width=0, layer='below', row='all', col=1,
                          annotation_text=f'{HAND_NAME[hand]} task', annotation_position='top left')
    fig.add_hline(y=p['table_mm'], line_dash='dash', line_color='grey', row=1, col=1)
    fig.add_hline(y=p['pinch_mm'], line_dash='dash', line_color='grey', row=2, col=1)
    fig.update_yaxes(range=[0, 150], row=1, col=1)
    fig.update_yaxes(range=[0, 120], row=2, col=1)
    fig.update_xaxes(title_text='time [s]', row=2, col=1)
    fig.update_layout(height=height, title=f'<b>{tr.name}</b> – task of each hand (pinch on the table: both '
                                           f'below the dashed lines)', margin=dict(t=80, l=60, r=20, b=40))
    return fig


def plot_hand(tr, found, hand, height=560):
    """During the task of one hand: top, the thumb-index distance with the strokes (dots: dark = in a turning run,
    grey = not) and the turning time (yellow background); bottom, the main posture change (1st principal
    component of the posture), coloured by posture group (A green, B purple)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    task = found.attrs['tasks'][hand]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4],
                        subplot_titles=['thumb-index distance [mm] and strokes', 'posture (main change) and group'])
    if task is None:
        return fig.update_layout(title=f'{HAND_NAME[hand]}: task not found')
    f0, f1 = task[:2]
    t = tr.t[f0:f1]
    turn = found.attrs['turning'][hand]
    change = np.flatnonzero(np.diff(np.r_[0, turn[f0:f1].astype(int), 0]))
    for a, b in zip(change[::2], change[1::2]):
        fig.add_vrect(x0=t[a], x1=t[b - 1], fillcolor='#ffdd55', opacity=0.35, line_width=0, layer='below',
                      row=1, col=1)
    fig.add_trace(go.Scattergl(x=t, y=thumb_index(tr, hand)[f0:f1], mode='lines', name='thumb-index distance',
                               line=dict(color='black', width=1.1)), row=1, col=1)
    g = found[found.hand == hand]
    for run, name, color in ((True, 'stroke (turning)', HAND_COLOR[hand]), (False, 'stroke (alone)', '#999999')):
        s = g[g.turning == run]
        fig.add_trace(go.Scatter(x=s.t_s, y=thumb_index(tr, hand)[s.frame], mode='markers', name=name,
                                 marker=dict(size=6, color=color),
                                 customdata=np.c_[s.stroke, s.opening_mm, s.interval_s],
                                 hovertemplate='stroke %{customdata[0]}<br>t = %{x:.2f} s<br>opens %{customdata[1]:.0f}'
                                               ' mm<br>since previous %{customdata[2]:.2f} s<extra></extra>'),
                      row=1, col=1)
    group, pc = found.attrs['posture'][hand][f0:f1], found.attrs['posture_pc1'][hand][f0:f1]
    for name, color in POSTURE_COLOR.items():
        fig.add_trace(go.Scattergl(x=t[group == name], y=pc[group == name], mode='markers', name=f'posture {name}',
                                   marker=dict(size=3, color=color)), row=2, col=1)
    fig.update_xaxes(title_text='time [s]', row=2, col=1)
    fig.update_layout(height=height, title=f'<b>{tr.name}</b> – {HAND_NAME[hand]}: {len(g)} strokes',
                      margin=dict(t=80, l=60, r=20, b=40))
    return fig


def signals(tr, found):
    """The lines of the video: thumb-index distance, posture (main change) and palm speed of each hand."""
    hs = found.attrs['hands']
    return {
        'thumb-index distance [mm]': {HAND_NAME[h]: thumb_index(tr, h) for h in hs},
        'posture (main change)': {HAND_NAME[h]: found.attrs['posture_pc1'][h] for h in hs},
        'palm speed [mm/s]': {HAND_NAME[h]: hand_speed(tr, h, 0.1) for h in hs},
    }


def events(found):
    """Video labels: the start and end of each hand's task, and the strokes (unlabelled, counted)."""
    fps = found.attrs['fps']
    rows = []
    for hand, task in found.attrs['tasks'].items():
        if task:
            rows += [(task[0] / fps, f'{HAND_NAME[hand].upper()}: START', HAND_COLOR[hand], False),
                     (task[1] / fps, f'{HAND_NAME[hand].upper()}: END', HAND_COLOR[hand], False)]
    rows += [(r.t_s, '', HAND_COLOR[r.hand], True) for r in found.itertuples()]
    return pd.DataFrame(rows, columns=['t_s', 'label', 'color', 'counted']).sort_values('t_s', ignore_index=True)


def status(tr, found):
    """(frames,) text for the video: the hand working and its posture group, e.g. 'right hand: posture A'."""
    out = np.full(tr.n_frames, '', dtype=object)
    for hand in found.attrs['hands']:
        g = found.attrs['posture'][hand]
        out[g != ''] = [f'{HAND_NAME[hand]}: posture {x}' for x in g[g != '']]
    return out


STATUS_COLOR = {f'{HAND_NAME[h]}: posture {x}': c for h in HAND_NAME for x, c in POSTURE_COLOR.items()}
