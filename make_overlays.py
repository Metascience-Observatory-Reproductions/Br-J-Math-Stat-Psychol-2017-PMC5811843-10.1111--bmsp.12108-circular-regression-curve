"""Overlay the generated values on Figure 2 of the article PDF.

Left: the figure as published. Right: the same crop with
  - every dot that replay.py reproduces circled in red,
  - the generated value (Predictor, Circular outcome) drawn as a black cross, at the position that the
    axis calibration of axes.csv gives it,
  - dots that are not reproduced circled in grey (there are none in this figure),
  - the reproduced group labelled with its stream positions and constants.

Writes overlays/figure_2_overlay.png. Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1111--bmsp.12108.pdf"
DOTS = HERE / "Br-J-Math-Stat-Psychol-2017-PMC5811843-10.1111--bmsp.12108-circular-regression-curve.csv"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
PAGE = 6


def calibration(axis):
    """(a, b) of pt = a + b * value for one axis, from the tick marks of axes.csv."""
    t = [(float(r["tick_pt"]), float(r["tick_label"])) for r in csv.DictReader(open(HERE / "axes.csv"))
         if r["axis"] == axis]
    b, a = np.polyfit([p[1] for p in t], [p[0] for p in t], 1)
    return a, b


def main():
    OUT.mkdir(exist_ok=True)
    gen = {r["dot"]: r for r in csv.DictReader(open(HERE / "compare.csv"))}
    ax_, bx_ = calibration("Predictor")
    ay_, by_ = calibration("Circular outcome")
    dots = []
    for r in csv.DictReader(open(DOTS)):
        g = gen.get(r["dot"])
        d = {"x": float(r["x_pt"]), "y": float(r["y_pt"]), "ok": False}
        if g:
            gx, gy = float(g["Predictor_generated"]), float(g["Circular outcome_generated"])
            d.update(gx_pt=ax_ + bx_ * gx, gy_pt=ay_ + by_ * gy,
                     diff=max(abs(float(g["Predictor_diff"])), abs(float(g["Circular outcome_diff"]))),
                     ok=True)
        dots.append(d)
    sim = [d for d in dots if d["ok"]]
    other = [d for d in dots if not d["ok"]]

    page = fitz.open(PDF)[PAGE - 1]
    clip = fitz.Rect(80, 452, 385, 600)           # the plot with its axes and axis titles
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]

    fig, axes = plt.subplots(1, 2, figsize=(15, 15 * clip.height / clip.width / 2 + 1.0), dpi=200)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 2 as published", fontsize=11)
    axes[1].set_title(f"Figure 2: {len(sim)} of {len(dots)} dots reproduced by R set.seed(101); rnorm()", fontsize=11)
    ax = axes[1]
    if other:
        ax.scatter([d["x"] for d in other], [d["y"] for d in other], s=30, facecolors="none", edgecolors="0.55", linewidths=0.6)
    ax.scatter([d["x"] for d in sim], [d["y"] for d in sim], s=28, facecolors="none", edgecolors="#d62728", linewidths=0.6)
    ax.scatter([d["gx_pt"] for d in sim], [d["gy_pt"] for d in sim], s=12, marker="+", color="black", linewidths=0.5)
    ax.annotate("draws 0-41 and 43-99 of set.seed(101)\nPredictor: -2 + 1.5 z[0..99]\n"
                "Circular outcome: atan2(2.1 - 0.4 x + z[200..299], 1.1 + 0.3 x + z[100..199])",
                (clip.x1 - 8, ay_ + by_ * -110), ha="right", va="center", fontsize=6, color="#d62728",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d62728", lw=0.4, alpha=0.9))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    maxd = max(d["diff"] for d in sim)
    fig.text(0.5, 0.075, f"largest |published - generated| in this figure: {maxd:.4f} axis units "
             "(Predictor in units, Circular outcome in degrees)", ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.13, wspace=0.03)
    fig.savefig(OUT / "figure_2_overlay.png")
    plt.close(fig)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
