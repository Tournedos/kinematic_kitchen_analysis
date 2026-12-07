"""
Videos of a recording with the 3D data drawn on them, to check the tracking and the detections by eye.

The 3D landmarks (the same tensor that is analysed) are projected into one camera with the calibration and drawn
on its original video. This needs the **recording folder** (the Take_*.mkv videos and
athena/calibration_report.json), not only the .npz file.

    from analysis import video
    video.cameras(rec_dir, tr)                                     # which camera shows the hands best
    video.render(tr, rec_dir, hands.signals(tr))                    # any task: skeleton + signals over time
    video.render_taps(tr, taps, rec_dir, camera='cam_6', hand='R')  # finger tapping: + the detected taps
    video.render_taps(tr, taps, rec_dir, hand='both', speed=1)      # whole recording, real time
    video.render_taps_hands(tr, taps, rec_dir, cameras)              # ONE video: right hand zoomed, then left hand
    video.render_hands(tr, rec_dir, periods, camera)                 # ONE video: each hand zoomed during its period

Camera names are ATHENA's (cam_1 ... cam_9, see athena/calibration_report.json for the serial of each).
"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import dtx_kitchen as dk
from dtx_kitchen.quality import CLASS_COLOR

from . import tapping
from .hands import HAND_COLOR, HAND_NAME
from .hands import signals as hand_signals

HAND_FIRST = {'R': 33, 'L': 54}     # index of the wrist of each hand in the 75 landmarks
TIPS = {'thumb': 4, 'index': 8, 'middle': 12, 'ring': 16, 'pinky': 20}


def _bgr(hex_color):
    h = hex_color.lstrip('#')
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


FINGER_BGR = {f: _bgr(c) for f, c in tapping.FINGER_COLOR.items()} | {'thumb': (255, 255, 255)}
CLASS_BGR = {k: _bgr(c) for k, c in CLASS_COLOR.items()}
JOINT_RADIUS = 2                       # radius [px] of the joint dots on the camera image (small: not hiding the fingers)


# ---------------------------------------------------------------------------------------------- cameras
def load_cameras(rec_dir):
    """{camera name: dict(serial, K, R, T, video)} from <rec_dir>/athena/calibration_report.json."""
    rec_dir = Path(rec_dir)
    rep = json.loads((rec_dir / 'athena' / 'calibration_report.json').read_text())
    return {c['name']: dict(serial=c['serial'], K=np.array(c['K']), R=np.array(c['R']), T=np.array(c['T_mm']),
                            size=tuple(c['image_size']), video=rec_dir / c['video'])
            for c in rep['cameras']}


def project(cam, X):
    """Pixel coordinates (..., 2) of 3D points X (..., 3) [mm] in camera cam (pinhole, no lens distortion)."""
    Xc = X @ cam['R'].T + cam['T']
    return (Xc @ cam['K'].T)[..., :2] / Xc[..., 2:3]


def cameras(rec_dir, tr):
    """One row per camera: serial, video file, hand size in the image (wrist -> middle knuckle, median px) and %
    of frames where the hand is inside the image. Bigger hands = easier to check by eye."""
    rows = []
    for name, cam in load_cameras(rec_dir).items():
        uv = project(cam, tr.d3)
        w, h = cam['size']
        row = {'camera': name, 'serial': cam['serial'], 'video': cam['video'].name}
        for hand, first in HAND_FIRST.items():
            pts = uv[:, first:first + 21]
            row[f'{hand} hand size px'] = np.nanmedian(np.linalg.norm(pts[:, 0] - pts[:, 9], axis=-1))
            inside = ((pts[..., 0] >= 0) & (pts[..., 0] < w) & (pts[..., 1] >= 0) & (pts[..., 1] < h)).all(-1)
            row[f'{hand} in image %'] = 100 * inside.mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index('camera').round(0)


# ---------------------------------------------------------------------------------------------- drawing
def _crop_box(pts, size, margin=0.6, min_side=160):
    """Square crop (x0, y0, side) around 2D points (..., 2) over all frames (robust to a few outliers)."""
    p = pts.reshape(-1, 2)
    p = p[np.isfinite(p).all(1)]
    lo, hi = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
    side = int(max(min_side, (hi - lo).max() * (1 + margin)))
    side = min(side, *size)
    cx, cy = (lo + hi) / 2
    x0 = int(np.clip(cx - side / 2, 0, size[0] - side))
    y0 = int(np.clip(cy - side / 2, 0, size[1] - side))
    return x0, y0, side


def _draw_hand(img, pts, cls, tap_finger=None):
    """Hand skeleton on img: bones in grey, joints coloured by quality class; during a tap, a thick line between the
    thumb tip and the tapped fingertip, in the colour of the finger."""
    ok = np.isfinite(pts).all(1)
    P = np.round(np.nan_to_num(pts)).astype(int)
    for a, b in dk.HAND_BONES:
        if ok[a] and ok[b]:
            cv2.line(img, tuple(P[a]), tuple(P[b]), (200, 200, 200), 2, cv2.LINE_AA)
    for j in range(21):
        if ok[j]:
            cv2.circle(img, tuple(P[j]), JOINT_RADIUS, CLASS_BGR[int(cls[j])], -1, cv2.LINE_AA)
    if tap_finger and ok[TIPS['thumb']] and ok[TIPS[tap_finger]]:
        cv2.line(img, tuple(P[TIPS['thumb']]), tuple(P[TIPS[tap_finger]]), FINGER_BGR[tap_finger], 5, cv2.LINE_AA)


RED, GREY = (0, 0, 255), (150, 150, 150)


def _text(img, s, org, scale=0.6, color=(255, 255, 255), thick=1):
    """Outlined text; returns the x where it ends (to write more on the same line)."""
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return org[0] + cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]


def _tap_panel(W, H, t, D, fps, g, rej, contact_mm, window_s, ymax, flash_s, title):
    """Scrolling plot of one hand's thumb-fingertip distances around time t, with the taps (red X = out of order),
    the rejected taps (grey ring: the whole hand was moving) and a cursor at t. Below it, the most recent tap so far
    (the one just made: it stays until the next tap) and the legend of the markers."""
    img = np.full((H, W, 3), 25, np.uint8)
    cv2.line(img, (0, 0), (W, 0), (90, 90, 90), 2)                    # separator when panels are stacked
    compact = H < 500                                                 # 2 panels stacked (both hands)
    L, R, T, B = 60, 20, 50, H - (95 if compact else 170)             # plot area
    t0, t1 = t - window_s / 2, t + window_s / 2
    X = lambda tt: (L + (np.asarray(tt) - t0) / window_s * (W - L - R)).astype(int)
    Y = lambda d: (B - np.clip(np.asarray(d), 0, ymax) / ymax * (B - T)).astype(int)
    for v in range(0, int(ymax) + 1, 20):                             # grid
        cv2.line(img, (L, int(Y(v))), (W - R, int(Y(v))), (60, 60, 60), 1)
        _text(img, f'{v}', (10, int(Y(v)) + 5), 0.45, (170, 170, 170))
    for x in range(L, W - R, 14):                                     # contact threshold (dashed)
        cv2.line(img, (x, int(Y(contact_mm))), (min(x + 7, W - R), int(Y(contact_mm))), (150, 150, 150), 1)
    for s in np.arange(np.ceil(t0), t1, 1.0):                         # time ticks every second
        cv2.line(img, (int(X(s)), B), (int(X(s)), B + 6), (170, 170, 170), 1)
        _text(img, f'{s:.0f} s', (int(X(s)) - 14, B + 24), 0.45, (170, 170, 170))
    f0, f1 = max(0, int(t0 * fps)), min(len(D), int(np.ceil(t1 * fps)) + 1)
    tt = np.arange(f0, f1) / fps
    for j, f in enumerate(tapping.FINGERS):
        d = D[f0:f1, j]
        ok = np.isfinite(d)
        pts = np.stack([X(tt[ok]), Y(d[ok])], -1).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, FINGER_BGR[f], 2, cv2.LINE_AA)
    for _, r in g[(g.t_s >= t0) & (g.t_s <= t1)].iterrows():          # taps
        c = (int(X(r.t_s)), int(Y(r.distance_mm)))
        if r.in_order == 0:
            cv2.drawMarker(img, c, RED, cv2.MARKER_TILTED_CROSS, 18, 3)
        cv2.circle(img, c, 8, FINGER_BGR[r.finger], -1, cv2.LINE_AA)
        cv2.circle(img, c, 8, (0, 0, 0), 1, cv2.LINE_AA)
        _text(img, str(int(r.tap)), (c[0] - 8, c[1] + 26), 0.45)
    for _, r in rej[(rej.t_s >= t0) & (rej.t_s <= t1)].iterrows():    # rejected taps
        cv2.circle(img, (int(X(r.t_s)), int(Y(r.distance_mm))), 9, GREY, 2, cv2.LINE_AA)
    cx = int(X(t))                                                    # cursor = now
    cv2.line(img, (cx, T - 10), (cx, B), (255, 255, 255), 1)
    _text(img, f'{title}: thumb-fingertip distance [mm]', (L, 30), 0.55)
    for k, f in enumerate(tapping.FINGERS):                            # legend
        _text(img, f, (W - R - 75 * (4 - k), 30), 0.5, FINGER_BGR[f])
    y1, y2 = (B + 55, B + 82) if compact else (B + 70, B + 105)       # the two info lines
    x = W - R - 215                                                   # legend of the markers (always shown)
    cv2.drawMarker(img, (x + 8, y1 - 5), RED, cv2.MARKER_TILTED_CROSS, 14, 2)
    _text(img, 'out of order', (x + 24, y1), 0.5)
    cv2.circle(img, (x + 8, y2 - 5), 8, GREY, 2, cv2.LINE_AA)
    _text(img, 'rejected: hand moving', (x + 24, y2), 0.5)
    done = g[g.t_s <= t + flash_s + 0.5 / fps]                        # taps so far (incl. the one flashing)
    if len(done):
        r = done.iloc[-1]
        order = '' if np.isnan(r.in_order) else ('in order' if r.in_order else 'OUT OF ORDER')
        more = f'interval {r.interval_s:.2f} s   {r.pct_reliable:.0f}% reliable' if np.isfinite(r.interval_s) else ''
        speed = f'hand {r.hand_speed_mm_s:.0f} mm/s'
        if compact:
            _text(img, f'most recent tap #{int(r.tap)}: {r.finger}   {order}', (L, y1), 0.7, FINGER_BGR[r.finger], 2)
            _text(img, f'at {r.t_s:.2f} s   {more}   {speed}', (L, y2), 0.5)
        else:
            _text(img, f'most recent tap #{int(r.tap)}: {r.finger}', (L, y1), 0.9, FINGER_BGR[r.finger], 2)
            _text(img, f'at {r.t_s:.2f} s   {order}', (L, y2), 0.6)
            _text(img, f'{more}   {speed}', (L, B + 135), 0.6)
    return img


# ---------------------------------------------------------------------------------------------- signal panel
PALETTE = ['#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#ff7f0e']
LINE_BGR = ({HAND_NAME[h]: _bgr(c) for h, c in HAND_COLOR.items()}      # lines named after a hand: its colour
            | {'red box': _bgr('#d62728'), 'blue box': _bgr('#1f77b4')})


def _ticks(lo, hi, n=4):
    """About n round values between lo and hi, for the grid."""
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if raw <= m * mag)
    return np.arange(np.ceil(lo / step) * step, hi + step / 2, step)


def _limits(lines, f0, f1):
    """y range of a group of lines over frames f0:f1 (1st-99th percentile, robust to a few spikes)."""
    v = np.concatenate([np.asarray(y[f0:f1], float) for y in lines.values()])
    v = v[np.isfinite(v)]
    if not len(v):
        return 0.0, 1.0
    lo, hi = np.percentile(v, 1), np.percentile(v, 99)
    pad = 0.08 * (hi - lo or 1)
    return lo - pad, hi + pad


def _signal_panel(W, H, t, fps, title, lines, ylim, window_s, events=(), event_text=False):
    """Scrolling plot of a group of lines {name: (frames,) array} around time t, with a cursor at t; the legend
    gives the value of each line at t. events: (t_s, label, BGR colour) drawn as vertical lines (with their label
    if event_text)."""
    img = np.full((H, W, 3), 25, np.uint8)
    cv2.line(img, (0, 0), (W, 0), (90, 90, 90), 2)
    L, R, T, B = 70, 20, 36, H - 30
    lo, hi = ylim
    t0, t1 = t - window_s / 2, t + window_s / 2
    X = lambda tt: (L + (np.asarray(tt) - t0) / window_s * (W - L - R)).astype(int)
    Y = lambda v: (B - (np.clip(np.asarray(v), lo, hi) - lo) / (hi - lo) * (B - T)).astype(int)
    for v in _ticks(lo, hi):                                          # grid
        cv2.line(img, (L, int(Y(v))), (W - R, int(Y(v))), (60, 60, 60), 1)
        _text(img, f'{v + 0:g}', (8, int(Y(v)) + 5), 0.45, (170, 170, 170))         # + 0: no '-0'
    for sec in np.arange(np.ceil(t0), t1, 1.0):                       # time ticks every second
        cv2.line(img, (int(X(sec)), B), (int(X(sec)), B + 5), (170, 170, 170), 1)
        _text(img, f'{sec:.0f} s', (int(X(sec)) - 14, B + 20), 0.42, (170, 170, 170))
    f0, f1 = max(0, int(t0 * fps)), int(np.ceil(t1 * fps)) + 1
    i = int(round(t * fps))
    legend = []
    for k, (name, y) in enumerate(lines.items()):
        color = LINE_BGR.get(name, _bgr(PALETTE[k % len(PALETTE)]))
        d = np.asarray(y[f0:f1], float)
        tt = np.arange(f0, f0 + len(d)) / fps
        ok = np.isfinite(d)
        if ok.sum() > 1:
            cv2.polylines(img, [np.stack([X(tt[ok]), Y(d[ok])], -1).reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)
        now = y[i] if i < len(y) else np.nan
        legend.append((f'{name} {now:.0f}' if np.isfinite(now) else name, color))
    n_text = 0
    for te, label, color in events:                                   # labelled moments
        if t0 <= te <= t1:
            cv2.line(img, (int(X(te)), T), (int(X(te)), B), color, 2)
            if event_text and label:
                _text(img, label, (int(X(te)) + 4, T + 14 + 16 * (n_text % 2)), 0.45, color)   # 2 rows: no overlap
                n_text += 1
    cx = int(X(t))                                                    # cursor = now
    cv2.line(img, (cx, T - 6), (cx, B), (255, 255, 255), 1)
    _text(img, title, (L, 24), 0.55)
    x = W - R
    for s, color in reversed(legend):                                 # legend, right-aligned, with the value now
        x -= cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 22
        _text(img, s, (x, 24), 0.5, color)
    return img


# ---------------------------------------------------------------------------------------------- rendering
def _ffmpeg():
    exe = Path(sys.executable).parent / 'ffmpeg'
    return str(exe) if exe.exists() else shutil.which('ffmpeg')


def _follow_boxes(UV, size, fps, zoom=3.0, smooth_s=1.0):
    """Crop that follows the hands: (x0, y0) per frame (n, 2) and side. Centre = mean of the hand points, smoothed
    over smooth_s (no shaking); side = zoom x the hand size (wrist -> middle knuckle, median) [px]."""
    from scipy.ndimage import uniform_filter1d
    P = np.concatenate(list(UV.values()), axis=1)                          # (n, 21 x hands, 2)
    c = np.nanmean(P, axis=1)
    t = np.arange(len(c))
    for k in range(2):                                                     # fill frames without points
        ok = np.isfinite(c[:, k])
        c[:, k] = np.interp(t, t[ok], c[ok, k]) if ok.any() else size[k] / 2
    c = uniform_filter1d(c, max(1, int(smooth_s * fps)), axis=0, mode='nearest')
    hand = np.nanmedian(np.concatenate([np.linalg.norm(u[:, 0] - u[:, 9], axis=-1) for u in UV.values()]))
    side = int(min(max(160, zoom * hand), *size))
    x0 = np.clip(c[:, 0] - side / 2, 0, size[0] - side).astype(int)
    y0 = np.clip(c[:, 1] - side / 2, 0, size[1] - side).astype(int)
    return np.c_[x0, y0], side


def _render(tr, rec_dir, camera, hands, frames, speed, height, out, panel, marks=None, outlines=(), follow=False,
            panel_width=None):
    """Common part of the videos. Left: the camera image around the hands, with their projected 3D skeleton; with
    several cameras (camera = a list of names), their images one under the other. Right: panel(t, W, H), an image for
    time t. marks(i) -> ({hand: finger joined to the thumb by a thick line}, [(text, colour, size, thickness), ...]
    written at the bottom left of the first camera image) for frame i. outlines: [(points (n, 3) [mm], hex colour),
    ...] drawn as closed lines on every frame. height: of the whole video. follow: the crop follows the hands
    (instead of a fixed crop around everywhere they go). panel_width: width of the right part [px] (default 1.25 x
    the side of a camera image). Returns the path of the mp4."""
    names = [camera] if isinstance(camera, str) else list(camera)
    all_cams = load_cameras(rec_dir)
    fps = tr.fps
    f0, f1 = frames
    side_img = height // len(names) // 2 * 2                           # each camera image: a square of this side
    CLS = {h: tr.quality.cls[:, HAND_FIRST[h]:HAND_FIRST[h] + 21] for h in hands}
    views = []
    for name in names:
        cam = all_cams[name]
        UV = {h: project(cam, tr.d3[:, HAND_FIRST[h]:HAND_FIRST[h] + 21]) for h in hands}    # (frames, 21, 2)
        if follow:
            xy0, side = _follow_boxes({h: UV[h][f0:f1] for h in hands}, cam['size'], fps)
        else:
            x0, y0, side = _crop_box(np.concatenate([UV[h][f0:f1] for h in hands], axis=1), cam['size'])
            xy0 = np.tile([x0, y0], (f1 - f0, 1))
        lines = [(project(cam, X), _bgr(c)) for X, c in outlines]
        cap = cv2.VideoCapture(str(cam['video']))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        views.append(dict(name=name, cam=cam, UV=UV, xy0=xy0, side=side, scale=side_img / side, lines=lines, cap=cap))
    W_panel = int(panel_width or side_img * 1.25) // 2 * 2
    W, H = side_img + W_panel, side_img * len(names)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_fps = fps * speed
    cmd = [_ffmpeg(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
           '-r', f'{out_fps:g}', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
           '-movflags', '+faststart', str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(f0, f1):
            links, labels = marks(i) if marks else ({}, [])
            images = []
            for k, v in enumerate(views):
                ok, frame = v['cap'].read()
                if not ok:
                    break
                (x0, y0), side = v['xy0'][i - f0], v['side']
                crop = cv2.resize(frame[y0:y0 + side, x0:x0 + side], (side_img, side_img),
                                  interpolation=cv2.INTER_AREA if v['scale'] < 1 else cv2.INTER_CUBIC)
                for uv, color in v['lines']:
                    pts = ((uv - [x0, y0]) * v['scale']).round().astype(np.int32)
                    cv2.polylines(crop, [pts.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
                for h in hands:
                    _draw_hand(crop, (v['UV'][h][i] - [x0, y0]) * v['scale'], CLS[h][i], links.get(h))
                _text(crop, f'{v["name"]}   serial {v["cam"]["serial"]}', (15, 38), 1.0, thick=2)
                if k == 0:
                    y = side_img - 30
                    for text, color, size, thick in labels:
                        _text(crop, text, (20, y), size, color, thick)
                        y -= 50
                    _text(crop, tr.name, (15, 66), 0.5)
                    _text(crop, f't = {i / fps:6.2f} s   frame {i}   speed x{speed:g}', (15, 90), 0.5)
                images.append(crop)
            if len(images) < len(views):
                print(f'video ended at frame {i}')
                break
            proc.stdin.write(np.hstack([np.vstack(images), panel(i / fps, W_panel, H)]).tobytes())
    finally:
        for v in views:
            v['cap'].release()
        proc.stdin.close()
        proc.wait()
    print(f'{out}  ({(f1 - f0) / out_fps:.0f} s of video, {f1 - f0} frames, {f0 / fps:.1f}-{f1 / fps:.1f} s)')
    return out


def render(tr, rec_dir, signals, camera='cam_6', hands=('R', 'L'), t_range=None, speed=1.0, window_s=6.0,
           height=720, out=None, label='hands', events=None, count_label=None, flash_s=0.25, status=None,
           status_colors=None, outlines=(), follow=False):
    """Video to look at any task: left, the camera image around the hands with their projected 3D skeleton (joints
    coloured by quality class); right, the signals scrolling with time, one
    plot per group, with a cursor at 'now' and the value of each line at 'now' in the legend.

    signals   {title: {line name: (frames,) array}}, e.g. hands.signals(tr); lines named 'right hand' /
              'left hand' get the colour of that hand
    camera    a camera name, or a list of names: their images one under the other (e.g. ['cam_6', 'cam_2'])
    hands     skeletons drawn: ('R', 'L'), ('R',) or ('L',)
    t_range   (start_s, end_s); default: the whole recording
    speed     playback speed (1 = real time, 0.25 = 4x slower)
    window_s  time shown in the scrolling plots [s]
    events    labelled moments, a table with columns t_s, label, color (hex) and counted (True/False): a vertical
              line in the plots, and the label on the camera image for +- flash_s around it (no text if label is '')
    count_label  if given, e.g. 'deliveries': '<count_label> so far: n' on the camera image (counted events)
    status    (frames,) text per frame, e.g. where the hand is ('red box' ...): 'now: <text>' on the camera image,
              in the colour status_colors[text] (hex)
    outlines  [(points (n, 3) [mm], hex colour), ...] drawn as closed lines on the camera image, e.g. the box zones
    height    of the whole video [px] (with several cameras, each image is height / number of cameras)
    follow    True: the camera image follows the hand (centred on it, zoomed on its size); False: a fixed crop
              around everywhere the hands go
    out       output .mp4 (default: dk.settings.export_dir/<recording>_<label>.mp4: rendering again replaces it)
    Returns the path of the video."""
    fps = tr.fps
    ev = [] if events is None else [(r.t_s, r.label, _bgr(r.color), bool(r.counted)) for r in events.itertuples()]
    t_range = t_range or (0, tr.duration)
    f0, f1 = max(0, int(t_range[0] * fps)), min(tr.n_frames, int(t_range[1] * fps) + 1)
    groups = list(signals.items())
    ylim = {title: _limits(lines, f0, f1) for title, lines in groups}

    def panel(t, W, H):
        lines_ev = [(te, lab, col) for te, lab, col, _ in ev]
        H_groups = np.diff(np.linspace(0, H, len(groups) + 1).astype(int))
        return np.vstack([_signal_panel(W, hg, t, fps, title, lines, ylim[title], window_s, lines_ev, k == 0)
                          for k, ((title, lines), hg) in enumerate(zip(groups, H_groups))])

    def marks(i):
        t = i / fps
        labels = [(lab, col, 1.0, 3) for te, lab, col, _ in ev if lab and abs(te - t) <= flash_s]   # '': no text
        if count_label:
            n = sum(counted and te <= t for te, _, _, counted in ev)
            labels.insert(0, (f'{count_label} so far: {n}', (255, 255, 255), 0.8, 2))
        if status is not None and i < len(status) and status[i]:
            color = _bgr((status_colors or {}).get(status[i], '#ffffff'))
            labels.insert(0, (f'now: {status[i]}', color, 0.8, 2))
        return {}, labels

    out = out or Path(dk.settings.export_dir) / f'{tr.name}_{label}.mp4'
    use_marks = ev or count_label or status is not None
    return _render(tr, rec_dir, camera, tuple(hands), (f0, f1), speed, height, out, panel, marks if use_marks else None,
                   outlines, follow)


def render_taps(tr, taps, rec_dir, camera='cam_6', hand='R', t_range=None, speed=0.25, window_s=3.0, height=720,
                out=None, flash_s=0.05, follow=False):
    """Video to check the tap detection: left, the camera image around the hand(s) with the projected 3D skeleton
    (joints coloured by quality class, thumb-finger line during a tap); right,
    the thumb-fingertip distances scrolling with time, the detected taps, the rejected ones (grey) and a cursor at
    'now'.

    hand      'R', 'L', or 'both' (both skeletons, one plot per hand, stacked)
    t_range   (start_s, end_s); default: the taps of this hand (detected and rejected) +- 1 s, the whole recording
              for 'both'
    speed     playback speed (1 = real time, 0.25 = 4x slower)
    window_s  time shown in the scrolling plot [s]
    out       output .mp4 (default: dk.settings.export_dir/<recording>_<hand>_taps.mp4: rendering again replaces it)
    follow    True: the image follows the hand, zoomed on its size (to check one hand closely)
    Returns the path of the video."""
    fps = tr.fps
    hands = ('R', 'L') if hand == 'both' else (hand,)
    G = {h: taps[taps.hand == h].reset_index(drop=True) for h in hands}
    rej = tapping.rejected_taps(taps)
    REJ = {h: rej[rej.hand == h].reset_index(drop=True) for h in hands}
    if t_range is None:
        t = np.concatenate([G[hand].t_s.to_numpy(), REJ[hand].t_s.to_numpy()]) if hand != 'both' else []
        t_range = (t.min() - 1, t.max() + 1) if len(t) else (0, tr.duration)
    f0, f1 = max(0, int(t_range[0] * fps)), min(tr.n_frames, int(t_range[1] * fps) + 1)
    D = {h: tapping.thumb_distances(tr, h) for h in hands}
    YMAX = {h: float(np.ceil(np.nanpercentile(D[h][f0:f1], 99) / 20) * 20) for h in hands}
    TAP_FRAMES = {h: dict(zip(G[h].frame, G[h].finger)) for h in hands}                  # frame: finger
    contact_mm = taps.attrs.get('params', tapping.DEFAULTS)['contact_mm']
    flash = max(1, round(flash_s * fps))

    def panel(t, W, H):
        H_panels = np.diff(np.linspace(0, H, len(hands) + 1).astype(int))
        return np.vstack([_tap_panel(W, hp, t, D[h], fps, G[h], REJ[h], contact_mm, window_s, YMAX[h], flash / fps,
                                     tapping.HAND_NAME[h]) for h, hp in zip(hands, H_panels)])

    def marks(i):
        near = range(i - flash, i + flash + 1)
        size = 1.3 if len(hands) == 1 else 1.0
        links, labels = {}, []
        for h in hands:
            which = f' ({tapping.HAND_NAME[h]})' if len(hands) > 1 else ''
            now = next((TAP_FRAMES[h][k] for k in near if k in TAP_FRAMES[h]), None)
            if now:
                links[h] = now
                labels.append((f'TAP {now}{which}', FINGER_BGR[now], size, 3))
            if REJ[h].frame.isin(near).any():
                labels.append((f'rejected: hand moving{which}', GREY, size * 0.8, 2))
        return links, labels

    out = out or Path(dk.settings.export_dir) / f'{tr.name}_{hand}_taps.mp4'
    return _render(tr, rec_dir, camera, hands, (f0, f1), speed, height, out, panel, marks, follow=follow,
                   panel_width=height)       # the plots keep their width with several cameras (long texts)


def _join(parts, out):
    """One video from several videos of the same size, one after the other (no re-encoding). The parts are deleted."""
    out = Path(out)
    lst = out.with_name(out.stem + '_parts.txt')
    lst.write_text(''.join(f"file '{Path(p).resolve()}'\n" for p in parts))
    try:
        subprocess.run([_ffmpeg(), '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(lst),
                        '-c', 'copy', '-movflags', '+faststart', str(out)], check=True)
    finally:
        lst.unlink(missing_ok=True)
        for p in parts:
            Path(p).unlink(missing_ok=True)
    return out


def _cameras_of(camera, hands):
    """{hand: list of camera names}: camera is one name, a list (the same for every hand) or {hand: name or list}.
    Every hand must have the same number of cameras (the parts of one video must have the same size)."""
    cams = {h: camera[h] if isinstance(camera, dict) else camera for h in hands}
    cams = {h: [c] if isinstance(c, str) else list(c) for h, c in cams.items()}
    if len({len(c) for c in cams.values()}) > 1:
        raise ValueError(f'every hand needs the same number of cameras (one video): {cams}')
    return cams


def render_hands(tr, rec_dir, periods, camera=('cam_6', 'cam_2'), height=1080, speed=1.0, window_s=6.0, out=None,
                 label='hands'):
    """ONE video, one hand after the other: for each hand, its period, the image following that hand (zoomed on it)
    and its palm speed, position and height on the right (hands.signals).

    periods   {hand: (start_s, end_s)}, in the order they are shown, e.g. {'R': (0, 23.4), 'L': (23.4, 43.8)}
    camera    a name, a list of names (one under the other, the same for every hand) or {hand: name or list}
    out       output .mp4 (default: dk.settings.export_dir/<recording>_<label>.mp4: rendering again replaces it)
    Returns the path of the video."""
    out = Path(out or Path(dk.settings.export_dir) / f'{tr.name}_{label}.mp4')
    cams = _cameras_of(camera, periods)
    parts = []
    for k, (h, (t0, t1)) in enumerate(periods.items()):
        with contextlib.redirect_stdout(io.StringIO()):                 # no message for the temporary parts
            parts.append(render(tr, rec_dir, hand_signals(tr, hands=(h,)), camera=cams[h], hands=(h,),
                                t_range=(t0, t1), speed=speed, window_s=window_s, height=height, follow=True,
                                out=out.with_name(f'{out.stem}_part{k}.mp4')))
        print(f'  {HAND_NAME[h]}: {t0:.1f}-{t1:.1f} s, {" + ".join(cams[h])}')
    _join(parts, out)
    print(out)
    return out


def render_taps_hands(tr, taps, rec_dir, cameras, height=1080, speed=1.0, window_s=3.0, out=None):
    """ONE video to check the taps, one hand after the other: the right hand (from 1 s before its first tap, detected
    or rejected, to 1 s after its last), then the left hand; each part with the image following that hand (zoomed
    on it), its own cameras and the plot of that hand only.

    cameras   {hand: name or list of names}, e.g. {'R': ['cam_6', 'cam_5'], 'L': ['cam_6', 'cam_4']}, or one name /
              list for both hands
    out       output .mp4 (default: dk.settings.export_dir/<recording>_both_taps.mp4: rendering again replaces it)
    Returns the path of the video."""
    out = Path(out or Path(dk.settings.export_dir) / f'{tr.name}_both_taps.mp4')
    rej = tapping.rejected_taps(taps)
    periods = {}
    for h in ('R', 'L'):
        t = np.concatenate([taps.t_s[taps.hand == h].to_numpy(), rej.t_s[rej.hand == h].to_numpy()])
        if len(t):
            periods[h] = (max(0.0, t.min() - 1), min(tr.duration, t.max() + 1))
    cams = _cameras_of(cameras, periods)
    parts = []
    for k, (h, t_range) in enumerate(periods.items()):
        with contextlib.redirect_stdout(io.StringIO()):                 # no message for the temporary parts
            parts.append(render_taps(tr, taps, rec_dir, camera=cams[h], hand=h, t_range=t_range, speed=speed,
                                     window_s=window_s, height=height, follow=True,
                                     out=out.with_name(f'{out.stem}_part{k}.mp4')))
        print(f'  {HAND_NAME[h]}: {t_range[0]:.1f}-{t_range[1]:.1f} s, {" + ".join(cams[h])}')
    _join(parts, out)
    print(out)
    return out
