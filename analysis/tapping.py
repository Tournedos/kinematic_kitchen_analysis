"""
Finger tapping: detect the taps and compute the tapping measures.

A **tap** is a contact between the thumb tip and one of the four other fingertips. The exercise is a sequence of
taps, by default index -> middle -> ring -> pinky -> index ... (finger opposition). Classic thumb-index tapping is
the same with sequence=('index',).

How taps are found, per hand:
    1. distance from the thumb tip to each fingertip, per frame (mm);
    2. the thumb touches a finger when that finger is the closest one and is closer than `contact_mm`; the contact
       ends when its distance goes above `release_mm`, or when another finger becomes closer;
    3. contacts shorter than `min_contact_s` are tracking glitches and are dropped;
    4. the moment of a tap is the frame where the distance is smallest during the contact;
    5. a finger taps again only if it opened (distance above `release_mm`) since its previous tap;
    6. of two taps closer in time than `min_interval_s`, only the one with the closest fingers is kept;
    7. a tap is rejected when the whole hand is moving (wrist + knuckles faster than `max_hand_speed_mm_s`): the
       hand is changing position (e.g. folding before resting on the table), the fingers only pass close to the
       thumb. Rejected taps are left out of everything, but listed in rejected_taps(taps) and drawn in grey in the
       plots and videos, to check them.

    from analysis import tapping
    taps = tapping.detect_taps(tr)          # one row per tap, both hands
    tapping.rejected_taps(taps)             # candidates rejected because the whole hand was moving
    tapping.summary(taps)                   # tapping measures, one row per hand
    tapping.plot_taps(tr, taps)             # visual check of the detection
    tapping.plot_tap_measures(taps)         # measures tap by tap (slowing, fatigue)

Each hand is analysed on its own, so a recording can contain one hand, both hands one after the other, or both at
the same time.
"""
import numpy as np
import pandas as pd

import dtx_kitchen as dk
from dtx_kitchen.quality import CLASS_CODE

from . import recordings
from .hands import speed as hand_speed       # speed of the whole hand (palm) [mm/s]

FINGERS = ('index', 'middle', 'ring', 'pinky')
RELIABLE = CLASS_CODE['reliable']

DEFAULTS = dict(
    sequence=FINGERS,          # expected order of the taps (repeated); ('index',) = classic thumb-index tapping
    contact_mm=40.0,           # thumb-fingertip distance below which the fingers touch. Not 0: the landmarks are
                               # at the fingertips, not on the pads; measured contacts are 10-35 mm
    release_mm=50.0,           # the contact ends when the distance goes above this
    min_contact_s=0.05,        # shorter contacts are tracking glitches
    min_interval_s=0.1,        # two taps closer than this (> 10 taps/s): keep only the one with the closest fingers
    max_interval_factor=3.0,   # an interval longer than 3x the median interval is a pause (left out of measures)
    max_hand_speed_mm_s=120.0, # reject a tap if the whole hand moves faster than this around it (mean over
                               # +- 100 ms): changing position, not tapping. At rest ~4 mm/s (tracking noise); real
                               # taps <= 60 mm/s (the hand stays in place); hand folding / going to rest 210-700
)

TAP_COLUMNS = ['recording', 'hand', 'tap', 'finger', 't_s', 'interval_s', 'in_order', 'pause', 'distance_mm',
               'contact_s', 'hand_speed_mm_s', 'aperture_mm', 'close_speed_mm_s', 'pct_reliable', 'frame']
REJECTED_COLUMNS = ['recording', 'hand', 'finger', 't_s', 'distance_mm', 'hand_speed_mm_s', 'frame']
HAND_SPEED_WINDOW_S = 0.1      # hand_speed_mm_s: mean over +- 100 ms around the tap


def thumb_distances(tr, hand='R'):
    """(frames, 4) distance from the thumb tip to the index, middle, ring and pinky tips of hand 'R' or 'L' [mm]."""
    thumb = tr.xyz(f'{hand}_thumb_tip')
    return np.stack([np.linalg.norm(thumb - tr.xyz(f'{hand}_{f}_tip'), axis=1) for f in FINGERS], axis=1)


def _contacts(D, contact_mm, release_mm):
    """Contacts as a list of [finger (0-3), first frame, last frame]."""
    runs, cur, start = [], None, 0
    for i, row in enumerate(D):
        valid = np.isfinite(row)
        c = int(np.nanargmin(row)) if valid.any() else None
        if cur is not None:
            released = not row[cur] <= release_mm                       # NaN (missing) also ends the contact
            other = c is not None and c != cur and row[c] <= contact_mm and row[c] < row[cur]
            if released or other:
                runs.append([cur, start, i - 1])
                cur = None
        if cur is None and c is not None and row[c] <= contact_mm:
            cur, start = c, i
    if cur is not None:
        runs.append([cur, start, len(D) - 1])
    return runs


def _clean(runs, D, min_frames, release_mm):
    """Drop contacts that are too short, then join two contacts with the same finger if the finger did not let go
    in between (they were split by a glitch)."""
    runs = [r for r in runs if r[2] - r[1] + 1 >= min_frames]
    out = []
    for r in runs:
        if out and out[-1][0] == r[0] and np.nanmax(D[out[-1][2]:r[1] + 1, r[0]]) <= release_mm:
            out[-1][2] = r[2]
        else:
            out.append(list(r))
    return out


def _detect_hand(tr, hand, p):
    D = thumb_distances(tr, hand)
    fps = tr.fps
    runs = _clean(_contacts(D, p['contact_mm'], p['release_mm']), D, max(1, round(p['min_contact_s'] * fps)),
                  p['release_mm'])
    tap_list, last_of = [], {}                                          # [finger, first frame, last frame, tap frame]
    for f, a, b in runs:
        i = a + int(np.nanargmin(D[a:b + 1, f]))                       # moment of the tap
        if f in last_of and not np.nanmax(D[last_of[f]:i + 1, f]) > p['release_mm']:
            continue                                                    # the finger never opened since its last tap
        last_of[f] = i
        if tap_list and i - tap_list[-1][3] < p['min_interval_s'] * fps:
            if D[i, f] < D[tap_list[-1][3], tap_list[-1][0]]:          # too close in time: keep the closest fingers
                tap_list[-1] = [f, a, b, i]
            continue
        tap_list.append([f, a, b, i])
    v_hand, w = hand_speed(tr, hand), round(HAND_SPEED_WINDOW_S * fps)
    kept, rejected = [], []
    for f, a, b, i in tap_list:                                         # 7. the whole hand moving: not a tap
        v = v_hand[max(0, i - w):i + w + 1]
        v = float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan
        if v > p['max_hand_speed_mm_s']:
            rejected.append({'recording': tr.name, 'hand': hand, 'finger': FINGERS[f], 't_s': i / fps,
                             'distance_mm': D[i, f], 'hand_speed_mm_s': v, 'frame': i})
        else:
            kept.append((f, a, b, i, v))
    if not kept:
        return [], rejected
    closing = -np.gradient(D, axis=0) * fps                            # mm/s, + = fingers getting closer
    seq = list(p['sequence'])
    rows, last_frame_of = [], {}
    for k, (f, a, b, i, v) in enumerate(kept):
        prev = rows[-1] if rows else None
        start = prev['frame'] if prev else max(0, i - round(0.5 * fps))   # window before the tap
        finger = FINGERS[f]
        if prev is None or prev['finger'] not in seq:
            in_order = np.nan
        else:
            in_order = float(finger == seq[(seq.index(prev['finger']) + 1) % len(seq)])
        same = last_frame_of.get(f)                                     # previous tap of the same finger
        codes, _ = tr.quality.worst([dk.index(f'{hand}_thumb_tip'), dk.index(f'{hand}_{finger}_tip')],
                                    slice(start, i + 1))
        rows.append({
            'recording': tr.name, 'hand': hand, 'tap': k + 1, 'finger': finger, 't_s': i / fps,
            'interval_s': (i - prev['frame']) / fps if prev else np.nan,
            'in_order': in_order,
            'distance_mm': D[i, f],
            'contact_s': (b - a + 1) / fps,
            'hand_speed_mm_s': v,
            'aperture_mm': np.nanmax(D[same:i + 1, f]) if same is not None else np.nan,
            'close_speed_mm_s': np.nanmax(closing[start:i + 1, f]),
            'pct_reliable': 100 * float(np.mean(codes == RELIABLE)),
            'frame': i,
        })
        last_frame_of[f] = i
    intervals = np.array([r['interval_s'] for r in rows], float)
    limit = p['max_interval_factor'] * np.nanmedian(intervals) if np.isfinite(intervals).any() else np.inf
    for r in rows:
        r['pause'] = bool(r['interval_s'] > limit)
    return rows, rejected


def detect_taps(tr, hands=('R', 'L'), **params):
    """Detect the taps of each hand in trial tr. Returns a DataFrame with one row per tap:

        finger            finger touched by the thumb
        t_s               time of the tap [s] (smallest distance during the contact);  frame  same as frame number
        interval_s        time since the previous tap of the same hand [s]
        in_order          1 if the finger follows the previous one in the sequence, 0 if not (NaN for the first tap)
        pause             interval much longer than the others (left out of the measures)
        distance_mm       thumb-fingertip distance at the tap;  contact_s  duration of the contact [s]
        hand_speed_mm_s   speed of the whole hand (wrist + knuckles) around the tap, mean over +- 100 ms [mm/s].
                          Above max_hand_speed_mm_s the tap is rejected: see rejected_taps(taps)
        aperture_mm       largest thumb-fingertip distance since the previous tap of the same finger [mm]
                          (classic tapping: the opening amplitude)
        close_speed_mm_s  peak speed at which the fingertip approaches the thumb before the tap [mm/s]
        pct_reliable      % of frames, from the previous tap to this one, where both fingertips are 'reliable'

    params: any of DEFAULTS, e.g. detect_taps(tr, sequence=('index',), contact_mm=35)."""
    p = {**DEFAULTS, **params}
    rows, rejected = [], []
    for h in hands:
        r, x = _detect_hand(tr, h, p)
        rows, rejected = rows + r, rejected + x
    taps = pd.DataFrame(rows, columns=TAP_COLUMNS)
    taps.attrs['params'] = p
    taps.attrs['rejected'] = rejected
    return taps


def rejected_taps(taps):
    """Candidate taps rejected because the whole hand was moving (hand_speed_mm_s > max_hand_speed_mm_s)."""
    return pd.DataFrame(taps.attrs.get('rejected', []), columns=REJECTED_COLUMNS)


def _trend_pct(y):
    """Change from the first to the last value along a straight-line fit, in % of the first value."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if len(y) < 3:
        return np.nan
    slope, start = np.polyfit(np.arange(len(y)), y, 1)
    return 100 * slope * (len(y) - 1) / start if start else np.nan


def _cv(y):
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    return 100 * np.std(y) / np.mean(y) if len(y) > 1 and np.mean(y) else np.nan


def _rounds(fingers, seq):
    """Number of complete sequences done in order (not overlapping)."""
    n, k, L = 0, 0, len(seq)
    while k + L <= len(fingers):
        if fingers[k:k + L] == seq:
            n, k = n + 1, k + L
        else:
            k += 1
    return n


def summary(taps):
    """Tapping measures, one row per recording and hand: what is kept from a recording. Pauses are left out of the
    interval measures; rejected taps are left out of everything.

    who / when (from data/recordings.csv, or from the recording name: see recordings.info)
        recording, participant, session, date, time, task, trial, condition, hand
    main measure: speed and accuracy together
        correct_seq_per_s     complete sequences done in the right order, per second of tapping (x 30 = per 30 s).
                              Goes up when faster, down with mistakes (as in motor-sequence learning studies)
    how: speed, accuracy, rhythm
        round_s               mean time of one sequence (between two taps on its first finger) [s]
        rate_hz               taps per second = 1 / mean interval
        n_errors              taps that do not follow the expected sequence;  pct_in_order  % of taps that do
        round_cv_pct          variability of round_s [% of the mean]: rhythm, lower = more regular
        interval_cv_pct       variability of the interval between taps [%] (also varies from finger to finger)
    how: movements
        aperture_mm           mean opening of the fingers between their taps [mm]
        close_speed_mm_s      mean peak approach speed [mm/s]
    within the trial
        interval_change_pct   change of the interval from first to last tap (straight-line fit) [%]:
                              positive = the taps get slower
        aperture_change_pct   same for the aperture: negative = the movements get smaller (fatigue)
    what was used (how much to trust the row)
        n_taps                taps;  n_index ... n_pinky  per finger;  n_rounds  complete sequences in order
        n_pauses              intervals much longer than the others
        n_rejected            candidate taps rejected because the whole hand was moving
        duration_s            first to last tap [s]
        pct_reliable          mean % of reliable frames of the fingertips used
    """
    p = taps.attrs.get('params', DEFAULTS)
    seq = list(p['sequence'])
    rej = rejected_taps(taps)
    rows = []
    for (rec, hand), g in taps.groupby(['recording', 'hand'], sort=False):
        ok = g[~g.pause]
        first = g[g.finger == seq[0]].t_s.diff()
        first = first[first <= p['max_interval_factor'] * first.median()]
        n_rounds = _rounds(list(g.finger), seq)
        duration = g.t_s.iloc[-1] - g.t_s.iloc[0]
        rows.append({
            'recording': rec, **recordings.info(rec), 'hand': hand,
            'correct_seq_per_s': n_rounds / duration if duration > 0 else np.nan,
            'round_s': first.mean(),
            'rate_hz': 1 / ok.interval_s.mean(),
            'n_errors': int((g.in_order == 0).sum()),
            'pct_in_order': 100 * g.in_order.mean(),
            'round_cv_pct': _cv(first),
            'interval_cv_pct': _cv(ok.interval_s),
            'aperture_mm': g.aperture_mm.mean(),
            'close_speed_mm_s': g.close_speed_mm_s.mean(),
            'interval_change_pct': _trend_pct(ok.interval_s),
            'aperture_change_pct': _trend_pct(g.aperture_mm),
            'n_taps': len(g),
            **{f'n_{f}': int((g.finger == f).sum()) for f in FINGERS},
            'n_rounds': n_rounds,
            'n_pauses': int(g.pause.sum()),
            'n_rejected': int(((rej.recording == rec) & (rej.hand == hand)).sum()),
            'duration_s': duration,
            'pct_reliable': g.pct_reliable.mean(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- plots
HAND_NAME = {'R': 'right hand', 'L': 'left hand'}
FINGER_COLOR = {'index': '#1f77b4', 'middle': '#ff7f0e', 'ring': '#2ca02c', 'pinky': '#9467bd'}


def plot_taps(tr, taps, hands=None, height=None):
    """Thumb-fingertip distances of each hand over time (one line per finger) with the detected taps
    (circles, colour of the finger; x = out of the expected order; grey rings = rejected, the whole hand was
    moving). Dashed line: contact threshold."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    hands = hands or [h for h in ('R', 'L') if h in set(taps.hand)] or ['R', 'L']
    p = taps.attrs.get('params', DEFAULTS)
    fig = make_subplots(rows=len(hands), cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=[HAND_NAME[h] for h in hands])
    for row, h in enumerate(hands, start=1):
        D = thumb_distances(tr, h)
        for j, f in enumerate(FINGERS):
            fig.add_trace(go.Scattergl(x=tr.t, y=D[:, j], mode='lines', name=f'thumb–{f}', legendgroup=f,
                                       showlegend=row == 1, line=dict(color=FINGER_COLOR[f], width=1.2),
                                       hovertemplate=f'thumb–{f}<br>t = %{{x:.3f}} s<br>%{{y:.1f}} mm<extra></extra>'),
                          row=row, col=1)
        fig.add_hline(y=p['contact_mm'], line_dash='dash', line_color='gray', line_width=1, row=row, col=1)
        g = taps[taps.hand == h]
        if not g.empty:
            wrong = g.in_order == 0
            fig.add_trace(go.Scatter(
                x=g.t_s, y=g.distance_mm, mode='markers', name='taps', showlegend=row == 1,
                marker=dict(size=10, color=[FINGER_COLOR[f] for f in g.finger],
                            symbol=np.where(wrong, 'x', 'circle'), line=dict(color='black', width=1)),
                customdata=np.stack([g.tap, g.finger, g.interval_s, g.pct_reliable,
                                     np.where(wrong, 'OUT OF ORDER', ''), g.hand_speed_mm_s], -1),
                hovertemplate='tap %{customdata[0]}: %{customdata[1]} %{customdata[4]}<br>t = %{x:.3f} s<br>'
                              'interval %{customdata[2]:.3f} s<br>%{customdata[3]:.0f}% reliable<br>'
                              'hand %{customdata[5]:.0f} mm/s<extra></extra>'),
                row=row, col=1)
        rej = rejected_taps(taps)
        rej = rej[rej.hand == h]
        fig.add_trace(go.Scatter(
            x=rej.t_s, y=rej.distance_mm, mode='markers', name='rejected: hand moving', legendgroup='rejected',
            showlegend=row == 1, marker=dict(size=12, color='gray', symbol='circle-open', line=dict(width=2.5)),
            customdata=np.stack([rej.finger, rej.hand_speed_mm_s], -1).reshape(-1, 2),
            hovertemplate='rejected (not a tap): %{customdata[0]}<br>t = %{x:.3f} s<br>'
                          'hand %{customdata[1]:.0f} mm/s<extra></extra>'), row=row, col=1)
        fig.update_yaxes(title_text='thumb–fingertip [mm]', row=row, col=1)
    fig.update_xaxes(title_text='time [s]', row=len(hands), col=1)
    fig.update_layout(height=height or 320 * len(hands) + 80, title=f'<b>{tr.name}</b> – detected taps',
                      hovermode='closest', margin=dict(t=80, l=70, r=20, b=40))
    return fig


def plot_tap_measures(taps, height=None):
    """Measures tap by tap, one column per hand: interval, aperture, approach speed and hand speed at the tap,
    coloured by finger. An upward trend in the interval shows slowing; a downward trend in aperture or speed shows
    fatigue. Hand speed: dashed line = limit above which a tap is rejected."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    hands = [h for h in ('R', 'L') if h in set(taps.hand)]
    panels = [('interval_s', 'interval [s]'), ('aperture_mm', 'aperture [mm]'),
              ('close_speed_mm_s', 'approach speed [mm/s]'), ('hand_speed_mm_s', 'hand speed [mm/s]')]
    limit = taps.attrs.get('params', DEFAULTS)['max_hand_speed_mm_s']
    fig = make_subplots(rows=len(panels), cols=len(hands), shared_xaxes=True, shared_yaxes=True,
                        column_titles=[HAND_NAME[h] for h in hands], vertical_spacing=0.07, horizontal_spacing=0.05)
    for c, h in enumerate(hands, start=1):
        g = taps[(taps.hand == h) & ~taps.pause]
        for r, (col, title) in enumerate(panels, start=1):
            fig.add_trace(go.Scatter(x=g.tap, y=g[col], mode='lines', line=dict(color='lightgray', width=1),
                                     showlegend=False, hoverinfo='skip'), row=r, col=c)
            for f in FINGERS:
                gf = g[g.finger == f]
                fig.add_trace(go.Scatter(x=gf.tap, y=gf[col], mode='markers', name=f, legendgroup=f,
                                         showlegend=(r == 1 and c == 1), marker=dict(color=FINGER_COLOR[f], size=7),
                                         hovertemplate=f'tap %{{x}} ({f})<br>{title}: %{{y:.3g}}<extra></extra>'),
                              row=r, col=c)
            fig.update_yaxes(title_text=title if c == 1 else None, row=r, col=c)
        fig.add_hline(y=limit, line_dash='dash', line_color='red', line_width=1, row=len(panels), col=c)
    fig.update_xaxes(title_text='tap', row=len(panels))
    name = ', '.join(taps.recording.unique())
    fig.update_layout(height=height or 900, title=f'<b>{name}</b> – tap by tap', margin=dict(t=90, l=70, r=20, b=40))
    return fig
