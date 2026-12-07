"""
Where the coloured boxes are on the table, found from the camera images (not from the hand).

How a box is found, at one moment of the recording (all cameras together):
    1. search area: a disc of `search_mm` around where the fingertips work (median position of the index fingertips
       while the hands move), on a horizontal plane `z_mm` above the table, cut into a grid of points
       `step_mm` apart (seen from above);
    2. in each camera image, the pixels of the box colour (COLORS, see below); small specks (< 5 x 5 pixels) are
       removed;
    3. each grid point is projected into each camera with the calibration. A point is **box** when it falls on
       the box colour in at least half (`min_share`) of the cameras that see it. A point inside the box is on the
       box colour in every camera (box floor, or a box wall in front of it); a point outside is on the table in
       most cameras;
    4. clean-up: gaps smaller than 10 mm are closed (the objects inside the box hide its colour), the largest
       region is kept, holes inside it are filled;
    5. the box = **the smallest circle containing this region**: its centre (x, y) and its diameter. In 3D the box
       stands on the table (z = 0) under this circle.

When:
    start   frame 0: the hands rest away from the boxes (protocol)
    end     the last frame where both hands are at least `away_mm` from both boxes (seen from above), to check that
            the boxes did not move during the recording (shift_mm). The objects have moved by then (e.g. the red box
            is empty, the blue box full): the circle is found from the box walls and rim.

Colours (OpenCV HSV: hue 0-180, red at both ends, green 60, blue 120; saturation 0-255, 0 = grey; value 0-255,
brightness). Tuned on the room's (yellowish) light: the blue box looks grey-green to the cameras.

    from analysis import boxes
    bx = boxes.find(tr, rec_dir)       # one row per box: centre and diameter at the start, at the end, shift
    boxes.plot(bx)                     # the share of cameras on the box colour, seen from above, with the circles
"""
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from . import hands, video

COLORS = {                                   # box -> HSV ranges [(low, high), ...]
    'red': [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],
    'blue': [((45, 35, 90), (80, 120, 255))],
}
BOX_COLOR = {'red': '#d62728', 'blue': '#1f77b4'}
SETTINGS = dict(search_mm=300.0, step_mm=2.0, z_mm=5.0, min_share=0.5, away_mm=150.0)
HAND_LANDMARKS = slice(33, 75)               # the 42 landmarks of the two hands


def _image(cam, frame):
    cap = cv2.VideoCapture(str(cam['video']))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def _share(cams, frame, grid, colors, z_mm):
    """{box: (n,) share of the cameras that see each grid point on the box colour}."""
    pts = np.c_[grid, np.full(len(grid), z_mm)]
    on = {c: np.zeros(len(grid)) for c in colors}
    seen = np.zeros(len(grid))
    for cam in cams.values():
        img = _image(cam, frame)
        if img is None:
            continue
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        uv = np.round(video.project(cam, pts)).astype(int)
        w, h = cam['size']
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        seen += ok
        for c in colors:
            mask = np.zeros(img.shape[:2], np.uint8)
            for lo, hi in COLORS[c]:
                mask |= cv2.inRange(hsv, lo, hi)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))     # remove specks
            on[c][ok] += mask[uv[ok, 1], uv[ok, 0]] > 0
    return {c: np.where(seen >= 2, on[c] / np.maximum(seen, 1), 0.0) for c in colors}


def _circle(share, X, Y, inside, s):
    """Steps 3-5: box region -> smallest circle around it: (x, y, diameter) [mm]."""
    region = ndimage.binary_closing((share >= s['min_share']) & inside,
                                    np.ones((int(10 / s['step_mm']) | 1,) * 2))
    lab, n = ndimage.label(region)
    if n == 0:
        return np.nan, np.nan, np.nan
    largest = 1 + np.argmax(ndimage.sum(region, lab, range(1, n + 1)))
    box = ndimage.binary_fill_holes(lab == largest)
    (cx, cy), r = cv2.minEnclosingCircle(np.c_[X[box], Y[box]].astype(np.float32))
    return float(cx), float(cy), float(2 * r)


def _away_frame(tr, xy, away_mm):
    """Last frame where all the landmarks of both hands are at least away_mm (x, y) from every point of xy."""
    H = tr.d3[:, HAND_LANDMARKS, :2]
    d = np.min([np.nanmin(np.linalg.norm(H - p, axis=-1), axis=1) for p in xy], axis=0)
    ok = np.flatnonzero(d >= away_mm)
    return int(ok[-1]) if len(ok) else None


def find(tr, rec_dir, colors=('red', 'blue'), **settings):
    """One row per box (index = colour):

        x_mm, y_mm       centre of the box at the start (frame 0) [mm]
        diameter_mm      diameter of the smallest circle around the box, from the images [mm]
        end_x_mm, end_y_mm, end_diameter_mm   the same at the end (see the module description)
        shift_mm         how far the centre moved between start and end [mm]

    bx.attrs: 'settings', 'frames' (start, end), 'maps' (the share of cameras per grid point, for plot()).
    settings: any of SETTINGS, e.g. find(tr, rec_dir, min_share=0.6)."""
    s = {**SETTINGS, **settings}
    cams = video.load_cameras(rec_dir)
    tips = np.concatenate([tr.xyz(f'{h}_index_tip')[hands.speed(tr, h, 0.1) > 50] for h in ('R', 'L')])
    c = np.nanmedian(tips, axis=0)
    g = np.arange(-s['search_mm'], s['search_mm'] + s['step_mm'] / 2, s['step_mm'])
    X, Y = np.meshgrid(c[0] + g, c[1] + g)
    inside = np.hypot(X - c[0], Y - c[1]) <= s['search_mm']
    grid = np.c_[X.ravel(), Y.ravel()]

    maps, rows = {}, {}
    share = _share(cams, 0, grid, colors, s['z_mm'])
    for col in colors:
        maps['start', col] = share[col].reshape(X.shape)
        rows[col] = dict(zip(['x_mm', 'y_mm', 'diameter_mm'], _circle(maps['start', col], X, Y, inside, s)))
    start_xy = [(r['x_mm'], r['y_mm']) for r in rows.values() if np.isfinite(r['x_mm'])]
    end = _away_frame(tr, start_xy, s['away_mm']) if start_xy else None
    if end is not None:
        share = _share(cams, end, grid, colors, s['z_mm'])
    for col in colors:
        if end is None:
            ex = ey = ed = np.nan
        else:
            maps['end', col] = share[col].reshape(X.shape)
            ex, ey, ed = _circle(maps['end', col], X, Y, inside, s)
        r = rows[col]
        rows[col] |= dict(end_x_mm=ex, end_y_mm=ey, end_diameter_mm=ed,
                          shift_mm=float(np.hypot(ex - r['x_mm'], ey - r['y_mm'])))
    bx = pd.DataFrame.from_dict(rows, orient='index')
    bx.index.name = 'box'
    bx.attrs.update(settings=s, frames=(0, end), fps=tr.fps, maps=maps, grid=(X[0], Y[:, 0]))
    return bx


def plot(bx, height=420):
    """Seen from above, for each box at the start and at the end: the share of the cameras that see each point on
    the box colour (0 = none, 1 = all), the box region (>= min_share) and the circle found (start: solid, end:
    dashed)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    x, y = bx.attrs['grid']
    f0, f1 = bx.attrs['frames']
    fps = bx.attrs['fps']
    when = [('start', f0)] + ([('end', f1)] if f1 is not None else [])
    titles = [f'{col} box – {w} ({f / fps:.1f} s)' for col in bx.index for w, f in when]
    fig = make_subplots(rows=len(bx), cols=len(when), subplot_titles=titles, horizontal_spacing=0.08,
                        vertical_spacing=0.12)
    for i, (col, r) in enumerate(bx.iterrows(), start=1):
        half = 0.75 * np.nanmax([r.diameter_mm, r.end_diameter_mm, 60])
        for j, (w, _) in enumerate(when, start=1):
            fig.add_trace(go.Heatmap(z=bx.attrs['maps'][w, col], x=x, y=y, zmin=0, zmax=1, colorscale='Viridis',
                                     showscale=(i, j) == (1, 1), colorbar=dict(title='share of<br>cameras'),
                                     hovertemplate='x %{x:.0f} mm<br>y %{y:.0f} mm<br>share %{z:.2f}<extra></extra>'),
                          row=i, col=j)
            fig.add_trace(go.Contour(z=bx.attrs['maps'][w, col], x=x, y=y, showscale=False, hoverinfo='skip',
                                     contours=dict(start=bx.attrs['settings']['min_share'], end=1.1, size=2,
                                                   coloring='none'), line=dict(color='white', width=1)),
                          row=i, col=j)
            for (cx, cy, d), dash in (((r.x_mm, r.y_mm, r.diameter_mm), 'solid'),
                                      ((r.end_x_mm, r.end_y_mm, r.end_diameter_mm), 'dash')):
                if np.isfinite(cx):
                    fig.add_shape(type='circle', x0=cx - d / 2, x1=cx + d / 2, y0=cy - d / 2, y1=cy + d / 2,
                                  line=dict(color=BOX_COLOR.get(col, 'white'), width=3, dash=dash), row=i, col=j)
            k = (i - 1) * len(when) + j                                  # subplot number -> its x axis
            fig.update_xaxes(range=[r.x_mm - half, r.x_mm + half], title_text='x [mm]', row=i, col=j)
            fig.update_yaxes(range=[r.y_mm - half, r.y_mm + half], title_text='y [mm]',
                             scaleanchor='x' if k == 1 else f'x{k}', row=i, col=j)       # same mm scale on x and y
    fig.update_layout(height=height * len(bx), title='<b>Boxes found in the images</b> (seen from above)',
                      margin=dict(t=80, l=60, r=20, b=40))
    return fig
