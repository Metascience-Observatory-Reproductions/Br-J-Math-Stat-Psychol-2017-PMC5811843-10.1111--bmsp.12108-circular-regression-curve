"""Read the plotted dots of Figure 2 (page 6) out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as sources/10.1111--bmsp.12108.pdf
(open access, not redistributed with this repository). Writes three CSV files that the other scripts read:

  axes.csv            the tick marks of the two axes (PDF coordinate in pt and tick label)
  <name>.csv          one row per plotted dot, in the order the PDF draws them: PDF x and y (pt) and the
                      values read off the axes ("Predictor" and "Circular outcome")
  curve.csv           the vertices of the drawn regression curve, in axis units

How it works: the figure is an R base-graphics plot. Each dot is a small filled outline of an open circle
(1.8 pt wide); its centre is the centre of its bounding box. The x axis has 11 tick marks (labels -5 to 5)
and the y axis 7 (labels -180 to 180); each axis is calibrated by a least-squares line through its ticks
(value = a + b * pt). The largest tick residual is printed.

Run:  python extract_figure_points.py
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1111--bmsp.12108.pdf"
OUT = HERE / "Br-J-Math-Stat-Psychol-2017-PMC5811843-10.1111--bmsp.12108-circular-regression-curve.csv"
AXES = HERE / "axes.csv"
CURVE = HERE / "curve.csv"
PAGE = 6


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    dots, xticks, yticks, curve = [], [], [], None
    order = 0
    for d in page.get_drawings():
        order += 1
        r, ops = d["rect"], [it[0] for it in d["items"]]
        if d["type"] == "f" and abs(r.width - 1.8) < 0.1 and abs(r.height - 1.8) < 0.1:
            dots.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2})
        elif d["type"] == "s" and ops == ["l"] and r.width == 0 and 3 < r.height < 4:
            xticks.append(r.x0)
        elif d["type"] == "s" and ops == ["l"] and r.height == 0 and 3 < r.width < 4:
            yticks.append(r.y0)
        elif d["type"] == "s" and len(ops) > 5:
            curve = d
    xticks = np.array(sorted(xticks))
    yticks = np.array(sorted(yticks, reverse=True))          # lowest tick (-180) has the largest y in the PDF
    xlab, ylab = np.arange(-5, 6), np.arange(-180, 181, 60)
    assert len(xticks) == len(xlab) and len(yticks) == len(ylab), (len(xticks), len(yticks))
    bx, ax = np.polyfit(xticks, xlab, 1)
    by, ay = np.polyfit(yticks, ylab, 1)
    print(f"Predictor axis: value = {ax:.5f} + {bx:.6f} * x_pt; 11 ticks, largest residual {np.abs(ax + bx * xticks - xlab).max():.5f}")
    print(f"Circular outcome axis: value = {ay:.5f} + {by:.6f} * y_pt; 7 ticks, largest residual {np.abs(ay + by * yticks - ylab).max():.5f}")
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["axis", "tick_pt", "tick_label"])
        for p, v in zip(xticks, xlab):
            w.writerow(["Predictor", f"{p:.3f}", int(v)])
        for p, v in zip(yticks, ylab):
            w.writerow(["Circular outcome", f"{p:.3f}", int(v)])
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dot", "draw_order", "x_pt", "y_pt", "Predictor", "Circular outcome"])
        for i, d in enumerate(dots, 1):
            w.writerow([i, d["order"], f"{d['x']:.3f}", f"{d['y']:.4f}", f"{ax + bx * d['x']:.6f}", f"{ay + by * d['y']:.5f}"])
    pts = []
    for it in curve["items"]:
        pts += [it[1], it[2]] if it[0] == "l" else [it[1], it[4]]
    with open(CURVE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x_pt", "y_pt", "Predictor", "Circular outcome"])
        for q in pts:
            w.writerow([f"{q.x:.3f}", f"{q.y:.3f}", f"{ax + bx * q.x:.5f}", f"{ay + by * q.y:.4f}"])
    print(f"wrote {OUT.name}: {len(dots)} dots; wrote {AXES.name}, {CURVE.name} ({len(pts)} curve vertices)")


if __name__ == "__main__":
    main()
