"""Figure quality check shared by the notebook and slide_figures.py.

check_figure(fig) fails if any text overlaps other text, a data line, a band or a
legend, or is smaller than min_font points. Panels marked with
ax._skip_overlap_check = True (heatmaps, colorbars, networks) are skipped for
text-on-data checks, because text on colour is intended there.
"""
import numpy as np
from matplotlib.text import Text
from matplotlib.collections import PolyCollection
from matplotlib.transforms import Bbox

def check_figure(fig, min_font=7, pad_pt=1.5):
    # Fail if any text overlaps other text, a data line, a band or a legend, or is smaller than min_font pt
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pad = pad_pt * fig.dpi / 72
    issues = []
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    hidden.update([tick.label1, tick.label2])
    texts = [t for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip() and t.get_figure() is not None and t not in hidden]
    boxes = []
    for t in texts:
        b = t.get_window_extent(r)
        boxes.append(Bbox.from_extents(b.x0 - pad, b.y0 - pad, b.x1 + pad, b.y1 + pad))
    for t in texts:
        if t.get_fontsize() < min_font - 1e-6:
            issues.append(f"font {t.get_fontsize():.1f}pt < {min_font}pt: '{t.get_text()[:30]}'")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if boxes[i].overlaps(boxes[j]):
                issues.append(f"text overlaps text: '{texts[i].get_text()[:25]}' / '{texts[j].get_text()[:25]}'")
    for ax in fig.axes:
        if getattr(ax, "_skip_overlap_check", False):     # colorbars and heatmaps: text on colour is intended
            continue
        ax_box = ax.get_window_extent(r)
        grid = set(ax.get_xgridlines()) | set(ax.get_ygridlines())
        marks = []
        for ln in ax.get_lines():
            if ln in grid or not ln.get_visible() or (ln.get_alpha() is not None and ln.get_alpha() < 0.3):
                continue
            marks.append((ln.get_label(), ln.get_transform().transform(ln.get_xydata())))
        for c in ax.collections:
            if isinstance(c, PolyCollection) and (c.get_alpha() is None or c.get_alpha() >= 0.15):
                for p in c.get_paths():
                    marks.append(("band", c.get_transform().transform(p.vertices)))
        own = [(t, b) for t, b in zip(texts, boxes) if ax_box.overlaps(b)]
        for leg in [ax.get_legend()] + list(fig.legends):
            if leg is not None:
                own.append((Text(text="[legend box]"), leg.get_window_extent(r)))
        for label, xy in marks:
            dense = [xy[:1]]
            for a, b in zip(xy[:-1], xy[1:]):
                n = int(np.ceil(np.hypot(*(b - a)))) + 1
                dense.append(np.linspace(a, b, n)[1:])
            dense = np.vstack(dense)
            dense = dense[(dense[:, 0] >= ax_box.x0) & (dense[:, 0] <= ax_box.x1) &
                          (dense[:, 1] >= ax_box.y0) & (dense[:, 1] <= ax_box.y1)]
            for t, b in own:
                if b.count_contains(dense) > 0:
                    issues.append(f"'{t.get_text()[:25]}' overlaps {label}")
    issues = sorted(set(issues))
    if issues:
        raise AssertionError("Figure check failed:\n  " + "\n  ".join(issues))
    print(f"Figure check passed: no overlaps, all text >= {min_font}pt")
