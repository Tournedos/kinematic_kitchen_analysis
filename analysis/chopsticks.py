"""
Chopsticks: objects moved one by one, with chopsticks, from the red box to the blue box.

What is used
    the boxes      found in the camera images at the start of the recording (boxes.find): centre and the smallest
                   circle around each box, seen from above
    the fingertip  the **index fingertip** of the hand that holds the chopsticks (3D, from ATHENA): the tracked point
                   closest to the chopstick tips. (The palm stays about 10 cm beside the boxes.)

Zones (3D): where the fingertip is
    Above each box, a vertical cylinder: the box's circle plus `margin_mm` all around (the fingertip is a little
    beside the chopstick tips), from the table up to `zone_height_mm`. The fingertip is **in the red zone** when it
    is inside that cylinder (inside both: the box whose centre is nearer). The circle diameter is the measured one
    (`red_box_mm`, `blue_box_mm`) when given, otherwise the one found in the images.
    Clean-up: an exit from a zone shorter than `min_gap_s`, back into the same zone, is jitter: it counts as in.

Speed: when the fingertip moves
    The fingertip speed (3D, smoothed over 0.1 s). It is **slow** below `still_mm_s`: while grasping it moves
    slowly; between the boxes it moves fast. The object is dropped in the blue box without stopping.

Task start and end
    start      start='first_grab': the first time the fingertip stays in the red zone for at least `min_stay_s`;
               taking and positioning the chopsticks before does not count.
               start='movement': the first movement of the hand (palm speed above `start_speed_mm_s`)
    end        the end of the last release

Deliveries
    A **delivery** = the fingertip goes from the red zone to the blue zone (after the start). Its moment = entering
    the blue zone. Going back to the blue zone without passing by the red zone is not a new delivery.

Phases of each object (as in the pick-and-place literature: reach -> grasp -> transport -> release)
    reach      leaving the blue zone (previous object) -> the fingertip has entered the red zone and is slow
               (it has arrived in the red box)
    grasp      -> lift-off: the last moment the fingertip is slow before it leaves the red zone for the last time
               before the delivery. Aiming, closing, failed attempts (leaving the zone and coming back) are grasp
    transport  lift-off -> entering the blue zone (= the delivery): lifting the object and carrying it
    release    entering the blue zone -> leaving it: lowering, dropping the object, lifting the chopsticks out
    If the fingertip is never slow in the red zone, grasp goes from entering to leaving it. The first object starts
    at the task start; each next object starts where the previous one ends, so the objects cover the whole task.

    from analysis import boxes, chopsticks
    bx = boxes.find(tr, rec_dir)                       # where the boxes are
    found = chopsticks.detect_deliveries(tr, bx)       # one row per object delivered, with its 4 phases
    chopsticks.plot_deliveries(tr, found)              # visual check over time
    chopsticks.plot_top(tr, found)                     # visual check seen from above
    chopsticks.plot_objects(found)                     # the 4 phases of each object
    chopsticks.summary(tr, found)                      # the measures of the recording (one row)
"""
import numpy as np
import pandas as pd

from dtx_kitchen.quality import CLASS_CODE

from . import hands, recordings
from .boxes import BOX_COLOR
from .tapping import _cv

DEFAULTS = dict(
    hand='R',                  # the hand that holds the chopsticks
    red_box_mm=None,           # diameter of the circle around the red box, measured [mm]; None = from the images
    blue_box_mm=None,          # the same for the blue box (a square box: corner to corner)
    margin_mm=10.0,            # the zones are wider than the boxes by this much all around [mm]
    zone_height_mm=150.0,      # the zones go from the table up to this height [mm]
    still_mm_s=100.0,          # the fingertip is slow (grasping, arrived) below this speed [mm/s]
    min_gap_s=0.1,             # shorter exits from a zone (back into the same zone) are jitter
    start='first_grab',        # task start: 'first_grab' (first stay in the red zone) or 'movement' (first movement)
    min_stay_s=0.5,            # 'first_grab': the fingertip stays in the red zone at least this long (not just passing)
    start_speed_mm_s=50.0,     # 'movement': the hand starts moving when its palm speed goes above this
    expected_n=8,              # objects to move: a different number of deliveries is flagged
    max_box_shift_mm=20.0,     # a box that moved more than this between start and end of the recording is flagged
)
PHASES = ['reach', 'grasp', 'transport', 'release']
PHASE_COLOR = {'reach': '#2ca02c', 'grasp': '#d62728', 'transport': '#ff7f0e', 'release': '#1f77b4',
               'before start': '#777777', 'after end': '#777777'}
COLUMNS = ['recording', 'hand', 'object', 'start_s', 'reach_s', 'grasp_s', 'transport_s', 'release_s', 'object_s',
           'delivery_s', 'end_s', 'closest_mm', 'frame']
RELIABLE = CLASS_CODE['reliable']
TIP = {'R': 33 + 8, 'L': 54 + 8}     # index of the index fingertip of each hand in the 75 landmarks


def fingertip(tr, hand='R'):
    """(frames, 3) position of the index fingertip [mm]."""
    return tr.xyz(f'{hand}_index_tip')


# ---------------------------------------------------------------------------------------------- zones
def _zones_used(bx, p):
    """{box: (x, y, diameter)} [mm]: centre from the images, diameter measured if given, else from the images."""
    return {c: (bx.x_mm[c], bx.y_mm[c], p[f'{c}_box_mm'] or bx.diameter_mm[c]) for c in ('red', 'blue')}


def _runs(z):
    """[(value, first frame, end frame (excluded)), ...] for each run of the same value."""
    change = np.flatnonzero(z[1:] != z[:-1]) + 1
    return [(z[a], a, b) for a, b in zip(np.r_[0, change], np.r_[change, len(z)])]


def _zone(tr, zones, p):
    tip = fingertip(tr, p['hand'])
    d = {c: np.hypot(tip[:, 0] - x, tip[:, 1] - y) for c, (x, y, _) in zones.items()}
    inside = {c: (d[c] <= dia / 2 + p['margin_mm']) & (tip[:, 2] <= p['zone_height_mm'])
              for c, (_, _, dia) in zones.items()}
    z = np.full(tr.n_frames, '', dtype=object)
    z[inside['red']] = 'red'
    z[inside['blue']] = 'blue'
    both = inside['red'] & inside['blue']
    z[both] = np.where(d['red'][both] <= d['blue'][both], 'red', 'blue')
    runs = _runs(z)
    gap = p['min_gap_s'] * tr.fps
    for k in range(1, len(runs) - 1):                    # short exit between two moments in the same zone: jitter
        v, a, b = runs[k]
        if v == '' and b - a < gap and runs[k - 1][0] == runs[k + 1][0] != '':
            z[a:b] = runs[k - 1][0]
    return z


def _start_frame(tr, z, p):
    if p['start'] == 'movement':
        moving = np.flatnonzero(hands.speed(tr, p['hand'], 0.1) > p['start_speed_mm_s'])
        return int(moving[0]) if len(moving) else None
    stays = [a for v, a, b in _runs(z) if v == 'red' and b - a >= p['min_stay_s'] * tr.fps]
    return stays[0] if stays else None


# ---------------------------------------------------------------------------------------------- deliveries
def detect_deliveries(tr, bx, **params):
    """One row per object delivered (see the module description):

        object       1, 2, 3 ...
        start_s      when this object starts: end of the previous release (the task start for the 1st object)
        reach_s, grasp_s, transport_s, release_s    duration of each phase [s]
        object_s     time for this object = the 4 phases [s]
        delivery_s   moment of the delivery: the fingertip enters the blue zone (frame: its frame)
        end_s        end of the release: the fingertip leaves the blue zone
        closest_mm   closest the fingertip came to the centre of the blue box during the release (x, y) [mm]

    found.attrs: 'params', 'zones' {box: (x, y, diameter) used}, 'boxes' (bx), 'zone' (per frame: 'red', 'blue'
    or ''), 'start_s', 'end_s'.
    params: any of DEFAULTS, e.g. detect_deliveries(tr, bx, hand='L', blue_box_mm=95)."""
    p = {**DEFAULTS, **params}
    zones = _zones_used(bx, p)
    z = _zone(tr, zones, p)
    f_start = _start_frame(tr, z, p)
    tip = fingertip(tr, p['hand'])
    slow = hands.speed_of(tip, tr.fps, 0.1) < p['still_mm_s']
    bxy = np.array(zones['blue'][:2])
    rows, bounds = [], []
    if f_start is not None:
        prev_end, r_in, r_out, last = f_start, None, None, None
        for v, a, b in _runs(z):
            if b <= f_start or v == '':
                continue
            a = max(a, f_start)
            if v == 'red':
                r_in = a if r_in is None else r_in        # first entry in the red zone for this object
                r_out = b                                   # last exit so far
            elif v == 'blue' and last == 'red':             # red zone -> blue zone: a delivery
                still = r_in + np.flatnonzero(slow[r_in:r_out])       # slow moments in [r_in, r_out)
                settle, lift = (still[0], still[-1] + 1) if len(still) else (r_in, r_out)
                bounds.append((prev_end, settle, lift, a, b))
                rows.append({
                    'object': len(rows) + 1, 'start_s': prev_end / tr.fps,
                    'reach_s': (settle - prev_end) / tr.fps, 'grasp_s': (lift - settle) / tr.fps,
                    'transport_s': (a - lift) / tr.fps, 'release_s': (b - a) / tr.fps,
                    'object_s': (b - prev_end) / tr.fps, 'delivery_s': a / tr.fps, 'end_s': b / tr.fps,
                    'closest_mm': float(np.nanmin(np.linalg.norm(tip[a:b, :2] - bxy, axis=1))), 'frame': a})
                prev_end, r_in, r_out = b, None, None
            last = v
    found = pd.DataFrame(rows, columns=COLUMNS[2:])
    found.insert(0, 'hand', p['hand'])
    found.insert(0, 'recording', tr.name)
    found.attrs.update(params=p, zones=zones, boxes=bx, zone=z, bounds=bounds,
                       start_s=f_start / tr.fps if f_start is not None else np.nan,
                       end_s=bounds[-1][4] / tr.fps if bounds else np.nan)
    return found


def task_times(tr, found):
    """(start_s, end_s) of the task: see the module description."""
    return found.attrs['start_s'], found.attrs['end_s']


def phases(tr, found):
    """(frames,) the phase at each frame: 'reach', 'grasp', 'transport', 'release', 'before start', 'after end'."""
    out = np.full(tr.n_frames, 'before start', dtype=object)
    if not found.attrs['bounds']:
        return out
    for f0, settle, lift, a, b in found.attrs['bounds']:
        out[f0:settle], out[settle:lift], out[lift:a], out[a:b] = PHASES
    out[found.attrs['bounds'][-1][4]:] = 'after end'
    return out


# ---------------------------------------------------------------------------------------------- measures
def summary(tr, found):
    """The measures of one recording (one row): what is kept in results/chopsticks.csv.

    who / when (from data/recordings.csv, or from the recording name: see recordings.info)
        recording, participant, session, date, time, task, trial, condition, hand
    main measure
        completion_s        task start to the end of the last release [s]
    how
        object_s            mean time per object, from the 2nd object on [s] (the 1st includes getting started)
        first_object_s      time for the 1st object [s]
        object_cv_pct       variability of object_s [% of the mean]: lower = more regular
        reach_s, grasp_s, transport_s, release_s    mean time of each phase per object, from the 2nd object on [s]
        pct_grasp           % of the completion time spent grasping
    what was used (how much to trust the row)
        n_deliveries, expected_n, start_s, end_s
        red_box_shift_mm, blue_box_shift_mm   how far each box moved between the start and the end of the recording
        pct_reliable        % of the frames where the fingertip is reliable, between start and end
        to_check            reasons to check this recording on the video (empty = nothing special)
    """
    p = found.attrs['params']
    bx = found.attrs['boxes']
    start, end = task_times(tr, found)
    f0, f1 = (int(round(start * tr.fps)), int(round(end * tr.fps))) if np.isfinite(end) else (0, tr.n_frames)
    pct_reliable = 100 * float(np.mean(tr.quality.cls[f0:f1, TIP[p['hand']]] == RELIABLE))
    later = found.iloc[1:]
    completion = end - start
    flags = []
    if len(found) != p['expected_n']:
        flags.append(f'{len(found)} deliveries, expected {p["expected_n"]}')
    for c in ('red', 'blue'):
        if not bx.shift_mm[c] <= p['max_box_shift_mm']:
            flags.append(f'{c} box moved {bx.shift_mm[c]:.0f} mm' if np.isfinite(bx.shift_mm[c])
                         else f'{c} box not found at the start or at the end')
    if pct_reliable < 85:
        flags.append(f'fingertip {pct_reliable:.0f}% reliable')
    row = {
        'recording': tr.name, **recordings.info(tr.name), 'hand': p['hand'],
        'completion_s': completion,
        'object_s': later.object_s.mean(),
        'first_object_s': found.object_s.iloc[0] if len(found) else np.nan,
        'object_cv_pct': _cv(later.object_s),
        **{f'{ph}_s': later[f'{ph}_s'].mean() for ph in PHASES},
        'pct_grasp': 100 * found.grasp_s.sum() / completion if completion > 0 else np.nan,
        'n_deliveries': len(found), 'expected_n': p['expected_n'], 'start_s': start, 'end_s': end,
        'red_box_shift_mm': bx.shift_mm['red'], 'blue_box_shift_mm': bx.shift_mm['blue'],
        'pct_reliable': pct_reliable,
        'to_check': '; '.join(flags),
    }
    return pd.DataFrame([row])


# ---------------------------------------------------------------------------------------------- plots, video
def _phase_background(fig, tr, found):
    for v, a, b in _runs(phases(tr, found)):
        if v in PHASES:
            fig.add_vrect(x0=a / tr.fps, x1=b / tr.fps, fillcolor=PHASE_COLOR[v], opacity=0.15, line_width=0,
                          layer='below', row='all', col=1)


def plot_deliveries(tr, found, height=620):
    """Over time: top, the distance (seen from above) from the fingertip to the centre of each box, with the zone
    radius (dashed: below it = in the zone, if not too high); bottom, the fingertip height, with the zone height.
    Background: the phase (green reach, red grasp, orange transport, blue release). Numbered circles: the
    deliveries. Dashed vertical lines: task start and end."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    p = found.attrs['params']
    tip = fingertip(tr, p['hand'])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06,
                        subplot_titles=['fingertip – box centre, seen from above [mm]', 'fingertip height [mm]'])
    _phase_background(fig, tr, found)
    for c, (x, y, dia) in found.attrs['zones'].items():
        d = np.hypot(tip[:, 0] - x, tip[:, 1] - y)
        fig.add_trace(go.Scattergl(x=tr.t, y=d, mode='lines', name=f'to the {c} box', line=dict(color=BOX_COLOR[c],
                      width=1.3), hovertemplate=f'{c} box: %{{y:.0f}} mm<br>t = %{{x:.2f}} s<extra></extra>'),
                      row=1, col=1)
        r = dia / 2 + p['margin_mm']
        fig.add_hline(y=r, line_dash='dash', line_color=BOX_COLOR[c], row=1, col=1,
                      annotation_text=f'{c} zone ({r:.0f} mm)', annotation_position='top right')
        if c == 'blue' and len(found):
            fig.add_trace(go.Scatter(
                x=found.delivery_s, y=d[found.frame], mode='markers+text', name='delivery',
                text=found.object.astype(str), textposition='bottom center',
                marker=dict(size=11, color=BOX_COLOR[c], line=dict(color='black', width=1)),
                hovertemplate='delivery %{text}<br>t = %{x:.2f} s<extra></extra>'), row=1, col=1)
    fig.add_trace(go.Scattergl(x=tr.t, y=tip[:, 2], mode='lines', name='fingertip height', showlegend=False,
                               line=dict(color='black', width=1.2)), row=2, col=1)
    fig.add_hline(y=p['zone_height_mm'], line_dash='dash', line_color='grey', row=2, col=1,
                  annotation_text='top of the zones', annotation_position='top right')
    start, end = task_times(tr, found)
    for x, text in ((start, 'start'), (end, 'end')):
        if np.isfinite(x):
            fig.add_vline(x=x, line_dash='dash', line_color='black', annotation_text=text, row='all', col=1)
    for ph in PHASES:                                                   # legend of the background colours
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=ph,
                                 marker=dict(size=12, color=PHASE_COLOR[ph], opacity=0.4, symbol='square')))
    fig.update_yaxes(range=[0, 250], row=1, col=1)
    fig.update_xaxes(title_text='time [s]', row=2, col=1)
    fig.update_layout(height=height, title=f'<b>{tr.name}</b> – deliveries ({len(found)})',
                      margin=dict(t=80, l=60, r=20, b=40))
    return fig


def plot_top(tr, found, height=600):
    """Seen from above: the boxes (circle at the start: thick; at the end: dashed), their zones (thin dotted: circle
    + margin) and the fingertip path from the task start to the end, coloured by phase."""
    import plotly.graph_objects as go
    p = found.attrs['params']
    bx = found.attrs['boxes']
    tip = fingertip(tr, p['hand'])
    fig = go.Figure()
    ph = phases(tr, found)
    for name in PHASES:
        s = ph == name
        fig.add_trace(go.Scattergl(x=tip[s, 0], y=tip[s, 1], mode='markers', name=name,
                                   marker=dict(size=4, color=PHASE_COLOR[name]),
                                   customdata=np.c_[tr.t[s], tip[s, 2]],
                                   hovertemplate=name + '<br>t = %{customdata[0]:.2f} s<br>height %{customdata[1]:.0f}'
                                                        ' mm<extra></extra>'))
    for c, (x, y, dia) in found.attrs['zones'].items():
        ex, ey = bx.end_x_mm[c], bx.end_y_mm[c]
        for cx, cy, r, width, dash in ((x, y, dia / 2, 3, 'solid'), (ex, ey, dia / 2, 2, 'dash'),
                                       (x, y, dia / 2 + p['margin_mm'], 1, 'dot')):
            if np.isfinite(cx):
                fig.add_shape(type='circle', x0=cx - r, x1=cx + r, y0=cy - r, y1=cy + r,
                              line=dict(color=BOX_COLOR[c], width=width, dash=dash))
        fig.add_trace(go.Scatter(x=[x], y=[y], mode='markers', name=f'{c} box centre', showlegend=False,
                                 marker=dict(symbol='x', size=10, color=BOX_COLOR[c]),
                                 hovertemplate=f'{c} box<br>x %{{x:.0f}} mm<br>y %{{y:.0f}} mm<extra></extra>'))
    fig.update_yaxes(scaleanchor='x', title_text='y [mm]')
    fig.update_xaxes(title_text='x [mm]')
    fig.update_layout(height=height, title=f'<b>{tr.name}</b> – fingertip seen from above (start to end)',
                      margin=dict(t=70, l=60, r=20, b=40))
    return fig


def plot_objects(found, height=None):
    """One bar per object: how long each phase took (green reach, red grasp, orange transport, blue release)."""
    import plotly.graph_objects as go
    fig = go.Figure()
    for ph in PHASES:
        fig.add_trace(go.Bar(y=found.object.astype(str), x=found[f'{ph}_s'], name=ph, orientation='h',
                             marker_color=PHASE_COLOR[ph], hovertemplate=f'{ph}: %{{x:.2f}} s<extra></extra>'))
    fig.update_layout(barmode='stack', height=height or 120 + 34 * len(found), xaxis_title='time [s]',
                      yaxis=dict(title='object', autorange='reversed'), title='Phases of each object',
                      margin=dict(t=60, l=60, r=20, b=40))
    return fig


def signals(tr, found):
    """The lines of the video: fingertip to each box centre, fingertip height, fingertip speed (with the 'slow'
    limit as a flat line)."""
    p = found.attrs['params']
    tip = fingertip(tr, p['hand'])
    return {
        'fingertip to box centre [mm]': {f'{c} box': np.hypot(tip[:, 0] - x, tip[:, 1] - y)
                                         for c, (x, y, _) in found.attrs['zones'].items()},
        'fingertip height [mm]': {'height': tip[:, 2]},
        'fingertip speed [mm/s]': {'speed': hands.speed_of(tip, tr.fps, 0.1),
                                   'slow below': np.full(tr.n_frames, p['still_mm_s'])},
    }


def events(found):
    """The deliveries as video labels (for video.render): t_s, label, color, counted."""
    return pd.DataFrame({'t_s': found.delivery_s, 'label': 'DELIVERY ' + found.object.astype(str),
                         'color': BOX_COLOR['blue'], 'counted': True})


def outlines(found, n=72):
    """The box circles on the table, to draw on the video: [(points (n, 3) [mm], colour), ...]."""
    a = np.linspace(0, 2 * np.pi, n)
    return [(np.c_[x + dia / 2 * np.cos(a), y + dia / 2 * np.sin(a), np.zeros(n)], BOX_COLOR[c])
            for c, (x, y, dia) in found.attrs['zones'].items()]
