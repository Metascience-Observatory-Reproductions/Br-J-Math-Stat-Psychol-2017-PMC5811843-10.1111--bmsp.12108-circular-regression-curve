"""Consistency checks on the plotted dots of Figure 2; they need no generator beyond replay.py's R port.

Run:  python checks.py        (needs numpy; reads the CSV files written by extract_figure_points.py)
"""

import csv

import numpy as np

from replay import AXES, DATA, N, SEED, SKIPPED, TOL_PT, r_set_seed, recipe, rnorm_std, tolerances

rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
axes = list(csv.DictReader(open(AXES, encoding="utf-8")))
curve = list(csv.DictReader(open(DATA.parent / "curve.csv", encoding="utf-8")))
tol = tolerances(axes)
X = np.array([float(r["Predictor"]) for r in rows])
Y = np.array([float(r["Circular outcome"]) for r in rows])
xpt = np.array([float(r["x_pt"]) for r in rows])
idx = np.r_[0:SKIPPED, SKIPPED + 1:N]               # stream position of each dot

z = rnorm_std(r_set_seed(SEED), 1500)               # rnorm(1500) after set.seed(101)
x, th = recipe(z)

print("1. What was read from the PDF")
for axis in ("Predictor", "Circular outcome"):
    t = sorted((float(r["tick_pt"]), float(r["tick_label"])) for r in axes if r["axis"] == axis)
    p, v = np.array([a[0] for a in t]), np.array([a[1] for a in t])
    b, a = np.polyfit(p, v, 1)
    print(f"   {axis}: {len(t)} ticks, {abs(1 / b):.4f} pt per axis unit, largest tick residual "
          f"{np.abs(a + b * p - v).max():.5f} axis units; tolerance {TOL_PT} pt = {tol[axis]:.6f} axis units")
print(f"   {len(rows)} dots; Predictor from {X.min():.4f} to {X.max():.4f}, Circular outcome from {Y.min():.3f} to {Y.max():.3f}")

print("\n2. Differences, published - generated")
dx, dy = X - x[idx], Y - th[idx]
print(f"   Predictor: mean {dx.mean():+.6f}, largest |d| {np.abs(dx).max():.6f} axis units "
      f"({np.abs(dx).max() / tol['Predictor'] * TOL_PT:.4f} pt)")
print(f"   Circular outcome: mean {dy.mean():+.5f} deg, largest |d| {np.abs(dy).max():.5f} deg "
      f"({np.abs(dy).max() / tol['Circular outcome'] * TOL_PT:.4f} pt); {int((dy < 0).sum())} of {len(dy)} are negative")
for k in (3, 2, 1):
    n = int((np.abs(X - np.round(x[idx], k)) <= tol["Predictor"]).sum())
    print(f"   generated Predictor rounded to {k} decimals: {n} of {len(X)} dots still within tolerance")

print("\n3. Unconstrained fits (not forced to round numbers)")
b, a = np.polyfit(z[idx], X, 1)
print(f"   Predictor = {a:.4f} + {b:.4f} * z[draws 0-41, 43-99]   (recipe -2 + 1.5 z)")
# tan(theta) = y2 / y1, with y1 = b0I + b1I x + e1, y2 = b0II + b1II x + e2 and the errors e1, e2 the next
# 100 and 100 draws: sin(theta) * y1 - cos(theta) * y2 = 0 is linear in the four coefficients
s, c = np.sin(np.radians(Y)), np.cos(np.radians(Y))
e1, e2 = z[N:2 * N][idx], z[2 * N:3 * N][idx]
A = np.c_[s, s * X, -c, -c * X]
sol, *_ = np.linalg.lstsq(A, c * e2 - s * e1, rcond=None)
print(f"   y1 = {sol[0]:.4f} + {sol[1]:.4f} x + e1;  y2 = {sol[2]:.4f} + {sol[3]:.4f} x + e2   "
      f"(recipe 1.1 + 0.3 x, 2.1 - 0.4 x; e1 = draws 100-199, e2 = draws 200-299)")

print("\n4. Controls: the same recipe at other places of the stream")
cx = [(int((np.abs(X[:SKIPPED] - (-2 + 1.5 * z[o:o + SKIPPED])) <= tol["Predictor"]).sum()), o)
      for o in range(0, len(z) - SKIPPED)]
best = max(c for c in cx if c[1] != 0)
print(f"   Predictor, first {SKIPPED} dots against {len(cx)} start positions of rnorm(1500): {SKIPPED} of {SKIPPED} at "
      f"position 0; at any other start position at most {best[0]} (position {best[1]})")
cy = []
for o1 in range(0, 1200):
    for o2 in (o1 + 100,):
        yy = np.degrees(np.arctan2(2.1 - 0.4 * x[idx] + z[o2 + idx], 1.1 + 0.3 * x[idx] + z[o1 + idx]))
        cy.append((int((np.abs(Y - yy) <= tol["Circular outcome"]).sum()), o1))
bestY = max(c for c in cy if c[1] != 100)
print(f"   Circular outcome, errors e1 at draws k to k+99 and e2 at k+100 to k+199: {len(X)} of {len(X)} at k = 100; "
      f"at any other k in 0-1199 at most {bestY[0]} (k = {bestY[1]})")

print("\n5. The generated value that is not drawn")
print(f"   draw {SKIPPED} (0-based) is Predictor {x[SKIPPED]:.4f}, Circular outcome {th[SKIPPED]:.3f}; it is the smallest of the 100 "
      f"Predictor values (the smallest dot drawn is at {X.min():.4f}; largest of the 100: {x.max():.4f})")
print(f"   the x axis is labelled from -5 to 5; R's default axis margin of 4% would start at -5.4, so {x[SKIPPED]:.3f} lies "
      "outside it (assumption about the plotting call, not read from the PDF)")

print("\n6. The drawn curve and the dots")
cxv = np.array([float(r["Predictor"]) for r in curve])
cyv = np.array([float(r["Circular outcome"]) for r in curve])
pop = np.degrees(np.arctan2(2.1 - 0.4 * cxv, 1.1 + 0.3 * cxv))
print(f"   curve: {len(curve)} vertices from Predictor {cxv.min():.2f} to {cxv.max():.2f}; outcome {cyv[0]:.2f} deg at "
      f"{cxv[0]:.2f} and {cyv[-1]:.2f} deg at {cxv[-1]:.2f}")
print(f"   atan2 curve of the generating coefficients (2.1 - 0.4 x, 1.1 + 0.3 x) at the same x: {pop[0]:.2f} and {pop[-1]:.2f} deg; "
      f"largest difference to the drawn curve {np.abs(pop - cyv).max():.2f} deg")
print(f"   the text says the x axis has \"a range equal to the data range\"; the dots span {X.min():.2f} to {X.max():.2f}, "
      f"the axis and curve -5 to 5")
