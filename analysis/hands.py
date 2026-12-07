"""
Hand quantities shared by all tasks: where each hand is and how fast it moves.

The position of a hand is the mean of the wrist and the 4 knuckles (the palm): it follows the whole hand and not
the fingers.

    from analysis import hands
    hands.position(tr, 'R')          # (frames, 3) palm position [mm]
    hands.speed(tr, 'R')             # (frames,) palm speed [mm/s]
    hands.signals(tr)                # speed and position of both hands, grouped for plots and videos
    hands.plot(tr)                   # the same as an interactive plot
    hands.switch_time(tr)            # right hand first, then left hand: when the left hand takes over [s]
"""
import numpy as np

PALM = ('wrist', 'index_mcp', 'middle_mcp', 'ring_mcp', 'pinky_mcp')
HAND_NAME = {'R': 'right hand', 'L': 'left hand'}
HAND_COLOR = {'R': '#d62728', 'L': '#1f77b4'}


def position(tr, hand='R'):
    """(frames, 3) position of the palm (mean of the wrist and the 4 knuckles) [mm]."""
    return np.mean([tr.xyz(f'{hand}_{j}') for j in PALM], axis=0)


def speed(tr, hand='R', smooth_s=0.0):
    """(frames,) speed of the palm [mm/s]. smooth_s > 0: moving average over that time (removes the frame-to-frame
    jitter, e.g. 0.1 s for plots)."""
    return speed_of(position(tr, hand), tr.fps, smooth_s)


def speed_of(X, fps, smooth_s=0.0):
    """(frames,) speed of any point X (frames, 3) [mm/s], smoothed as in speed()."""
    v = np.linalg.norm(np.gradient(X, axis=0), axis=1) * fps
    n = int(round(smooth_s * fps))
    if n > 1:
        ok = np.isfinite(v)
        k = np.ones(n)
        v = np.convolve(np.where(ok, v, 0), k, 'same') / np.maximum(np.convolve(ok, k, 'same'), 1)
        v[~ok] = np.nan
    return v


def switch_time(tr):
    """For a recording where the right hand does the task first, then the left hand: the moment [s] that best
    separates them. It is where the right palm has travelled the most more than the left one (running sum of the
    speed difference at its highest): before it the right hand moves more, after it the left hand."""
    d = np.nan_to_num(speed(tr, 'R') - speed(tr, 'L'))
    return float(np.argmax(np.cumsum(d))) / tr.fps


def signals(tr, hands=('R', 'L'), smooth_s=0.1):
    """Speed and position of each hand, grouped by quantity: {title: {line name: (frames,) array}}.
    Used by plot() and by video.render()."""
    P = {h: position(tr, h) for h in hands}
    out = {'hand speed [mm/s]': {HAND_NAME[h]: speed(tr, h, smooth_s) for h in hands}}
    for k, axis in enumerate('xyz'):
        title = 'height z [mm]' if axis == 'z' else f'position {axis} [mm]'
        out[title] = {HAND_NAME[h]: P[h][:, k] for h in hands}
    return out


def plot(tr, sig=None, height=None):
    """Interactive plot of the signals (default: signals(tr)), one row per quantity, shared time axis."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    sig = sig or signals(tr)
    fig = make_subplots(rows=len(sig), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=list(sig))
    colors = {HAND_NAME[h]: c for h, c in HAND_COLOR.items()}
    for row, (title, lines) in enumerate(sig.items(), start=1):
        for name, y in lines.items():
            fig.add_trace(go.Scattergl(x=tr.t, y=y, mode='lines', name=name, legendgroup=name, showlegend=row == 1,
                                       line=dict(color=colors.get(name), width=1.2),
                                       hovertemplate=f'{name}<br>t = %{{x:.2f}} s<br>%{{y:.0f}}<extra></extra>'),
                          row=row, col=1)
    fig.update_xaxes(title_text='time [s]', row=len(sig), col=1)
    fig.update_layout(height=height or 220 * len(sig) + 80, title=f'<b>{tr.name}</b> – hands over time',
                      hovermode='x unified', margin=dict(t=80, l=60, r=20, b=40))
    return fig
