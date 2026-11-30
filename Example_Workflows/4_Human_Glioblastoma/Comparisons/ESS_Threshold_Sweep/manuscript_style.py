"""Shared geometry, fonts and checks for the threshold figure of ES batch gene filtering.

05_Plot_Glioblastoma_Threshold.py imports this. The layout grammar of the panel:

    title line                     bold, the panel's claim with its numbers
    % removed (top axis)           what each threshold costs in genes
    threshold axes                 batch ASW against t (log axis), workflow t as a dashed line
    program-structure axes         sharing the threshold axis
    t axis label
    UMAP row                       five thresholds, rigidly rotated onto the workflow's panel
    batch legend                   one marker per tumour

Every size is in inches at print size: the PNG is 554 pt wide (the content width of an A4 page), so
a 7 pt label here is a 7 pt label on the page. The script also writes the bounding boxes of its
sub-panels (inches from the PNG's top-left) to a JSON, for placing the panel letters.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WIDTH_IN = 554 / 72                    # 7.694 in, A4 content width, placed at 100%
DPI = 600
LEFT_IN, RIGHT_IN = 0.60, 0.12         # threshold axes margins (room for the y label / ticks)
FS = dict(title=8.5, label=7.5, tick=6.5, legend=6.5, small=6.3, anchor=6.8)
OKABE = dict(blue="#0072B2", orange="#E69F00", green="#009E73", vermillion="#D55E00",
             purple="#CC79A7", sky="#56B4E9", grey="#BBBBBB", anchor="#555555")
# plotly Dark24 without its near-black '#222A2A', alphabetical batch order: the palette the
# workflow notebook colours tumours with
DARK24_NO_BLACK = ["#2E91E5", "#E15F99", "#1CA71C", "#FB0D0D", "#DA16FF", "#B68100",
                   "#750D86", "#EB663B", "#511CFB", "#00A08B", "#FB00D1", "#FC0080",
                   "#B2828D", "#6C7C32", "#778AAE", "#862A16", "#A777F1", "#620042",
                   "#1616A7", "#DA60CA", "#6C4516", "#0D2A63", "#AF0038"]
XLIM = (7.5e-4, 1.05)                  # identical threshold axis for both datasets
TICKS_TOP = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]


def setup():
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": FS["tick"],
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "xtick.minor.size": 1.5, "pdf.fonttype": 42})


def axes_in(fig, top_in, height_in, left_in=LEFT_IN, right_in=RIGHT_IN):
    """An axes placed by inches from the figure's top-left."""
    W, H = fig.get_figwidth(), fig.get_figheight()
    return fig.add_axes([left_in / W, 1 - (top_in + height_in) / H,
                         (W - left_in - right_in) / W, height_in / H])


def umap_row(fig, top_in, height_in, n=5, gap_in=0.08):
    W = fig.get_figwidth()
    w = (W - LEFT_IN - RIGHT_IN - gap_in * (n - 1)) / n
    return [axes_in(fig, top_in, height_in, left_in=LEFT_IN + i * (w + gap_in),
                    right_in=W - LEFT_IN - i * (w + gap_in) - w) for i in range(n)]


def pad_equal(axu, X):
    """Equal aspect by padding the limits, so every UMAP box keeps the same size."""
    xp, yp = 0.03 * np.ptp(X[:, 0]), 0.03 * np.ptp(X[:, 1])
    x0, x1 = X[:, 0].min() - xp, X[:, 0].max() + xp
    y0, y1 = X[:, 1].min() - yp, X[:, 1].max() + yp
    fig = axu.figure
    pos = axu.get_position()
    want = (pos.width * fig.get_figwidth()) / (pos.height * fig.get_figheight())
    if (x1 - x0) / (y1 - y0) < want:
        c, h = (x0 + x1) / 2, want * (y1 - y0) / 2
        x0, x1 = c - h, c + h
    else:
        c, h = (y0 + y1) / 2, (x1 - x0) / want / 2
        y0, y1 = c - h, c + h
    axu.set_xlim(x0, x1); axu.set_ylim(y0, y1)
    axu.set_xticks([]); axu.set_yticks([])


def pct(v):
    return f"{v:.0f}%" if v >= 1 else (f"{v:.1f}%" if v >= 0.1 else f"{v:.2f}%")


def box_in(fig, artist_or_bbox, r):
    """A rendered extent as inches from the figure's top-left: [x0, top, x1, bottom]."""
    bb = artist_or_bbox if hasattr(artist_or_bbox, "x0") else artist_or_bbox.get_window_extent(r)
    d = fig.dpi
    return [bb.x0 / d, fig.get_figheight() - bb.y1 / d, bb.x1 / d, fig.get_figheight() - bb.y0 / d]


def check_text(fig, extra_axes=()):
    """No text outside the figure and no two text boxes overlapping, measured on THIS draw."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    texts = list(fig.texts)

    def drawn_ticklabels(axis, lim):
        lo_, hi_ = min(lim), max(lim)
        out = []
        for tk in axis.get_major_ticks():
            if lo_ <= tk.get_loc() <= hi_:
                out += [lb for lb in (tk.label1, tk.label2) if lb.get_visible()]
        return out

    for a in fig.axes:
        texts += list(a.texts) + [a.title, a.xaxis.label, a.yaxis.label]
        texts += drawn_ticklabels(a.xaxis, a.get_xlim()) + drawn_ticklabels(a.yaxis, a.get_ylim())
    for lg in fig.legends:
        texts += list(lg.get_texts())
    boxes = []
    for t in texts:
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        b = t.get_window_extent(r)
        assert b.x0 >= -1 and b.x1 <= fb.x1 + 1 and b.y0 >= -1 and b.y1 <= fb.y1 + 1, \
            f"outside figure: {s[:50]}"
        boxes.append((s[:40], b))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]) and boxes[i][0] != boxes[j][0]:
                raise AssertionError(f"text overlap: {boxes[i][0]!r} / {boxes[j][0]!r}")
    return r


def write_geometry(path, fig, panels, r):
    """Sub-panel boxes for the panel letters, inches from the PNG's top-left."""
    json.dump(dict(width_in=fig.get_figwidth(), height_in=fig.get_figheight(), dpi=DPI,
                   panels={k: box_in(fig, v, r) for k, v in panels.items()}),
              open(path, "w"), indent=1)


def fit_text(fig, x, y, s, fs, frac=0.985, **kw):
    """Figure text that shrinks until it fits `frac` of the figure width: a fixed point size
    silently overflows when a line gets longer."""
    tt = fig.text(x, y, s, fontsize=fs, **kw)
    r = fig.canvas.get_renderer()
    while fs > 5.5 and tt.get_window_extent(r).width > frac * fig.bbox.width:
        fs -= 0.1
        tt.set_fontsize(fs)
    return tt
