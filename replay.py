"""Regenerate the 99 plotted dots of Figure 2 from R's set.seed(101); rnorm().

Paper: "Circular interpretation of regression coefficients", British Journal of Mathematical and
Statistical Psychology 71(1), 2017, 75-95. https://doi.org/10.1111/bmsp.12108

Figure 2 plots a predicted circular regression curve "together with the original data points": 99 dots
with a predictor value (x axis "Predictor") and a circular outcome in degrees (y axis "Circular outcome").
The dots are read from the vector graphics of the article PDF by extract_figure_points.py (written to the
CSV next to this script). This script regenerates them with NumPy only:

    set.seed(101)
    z  <- rnorm(300)                         # standard normals, in stream order
    x  <- -2 + 1.5 * z[1:100]                # Predictor: rnorm(100, -2, 1.5)
    y1 <- 1.1 + 0.3 * x + z[101:200]         # first component
    y2 <- 2.1 - 0.4 * x + z[201:300]         # second component
    Circular outcome <- atan2(y2, y1) * 180 / pi
    # 100 values are generated; the dot of draw 43 (1-based) is not in the figure

and compares every dot with the generated value. A dot position in a PDF has no printed digits: the
coordinates are stored to about 0.001 pt, and the axis tick marks themselves have a calibration residual
of up to 0.002 axis units. The comparison therefore uses a tolerance of TOL_PT = 0.0065 pt on each axis
(converted to axis units with the calibration of axes.csv; 0.4% of the 1.8 pt dot diameter), not a
printed rounding step.

R's generator is implemented here from its documented algorithm (set.seed scrambling, Mersenne Twister,
two uniforms per normal, Wichura's AS241 inverse normal); `Rscript replay.R` gives the same numbers
from R itself.

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Br-J-Math-Stat-Psychol-2017-PMC5811843-10.1111--bmsp.12108-circular-regression-curve.csv"
AXES = HERE / "axes.csv"
TOL_PT = 0.0065        # pt on each axis; see the docstring
SEED = 101
N = 100                # values generated
SKIPPED = 42           # 0-based draw whose dot is not drawn in the figure


# ---------------------------------------------------------------- R's RNG, in NumPy -------
def r_set_seed(seed):
    """R's set.seed(seed) for the default Mersenne-Twister: scramble, then load the state."""
    s = seed & 0xFFFFFFFF
    for _ in range(50):
        s = (69069 * s + 1) & 0xFFFFFFFF
    words = []
    for _ in range(625):
        s = (69069 * s + 1) & 0xFFFFFFFF
        words.append(s)
    key = np.array(words[1:], dtype=np.uint32)   # words[0] is R's dummy[0] (mti), reset to 624
    rs = np.random.RandomState()
    rs.set_state(("MT19937", key, 624, 0, 0.0))
    return rs


def unif_rand(rs, n):
    """n uniforms in (0, 1) as R's unif_rand(): 32-bit word * 2^-32, nudged off 0 and 1."""
    w = rs.randint(0, 2**32, size=n, dtype=np.uint32).astype(np.float64)
    u = w * 2.3283064365386963e-10
    i32 = 2.328306437080797e-10
    return np.where(u <= 0.0, 0.5 * i32, np.where(1.0 - u <= 0.0, 1.0 - 0.5 * i32, u))


def _poly(coefs, x):
    r = 0.0
    for c in reversed(coefs):
        r = r * x + c
    return r


def qnorm(p):
    """Wichura's AS241 (PPND16), as in R's qnorm()."""
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return q * _poly([3.3871328727963666080, 1.3314166789178437745e+2, 1.9715909503065514427e+3,
                          1.3731693765509461125e+4, 4.5921953931549871457e+4, 6.7265770927008700853e+4,
                          3.3430575583588128105e+4, 2.5090809287301226727e+3], r) / \
            _poly([1.0, 4.2313330701600911252e+1, 6.8718700749205790830e+2, 5.3941960214247511077e+3,
                   2.1213794301586595867e+4, 3.9307895800092710610e+4, 2.8729085735721942674e+4,
                   5.2264952788528545610e+3], r)
    r = p if q < 0 else 1.0 - p
    r = np.sqrt(-np.log(r))
    if r <= 5.0:
        r -= 1.6
        val = _poly([1.42343711074968357734, 4.63033784615654529590, 5.76949722146069140550,
                     3.64784832476320460504, 1.27045825245236838258, 2.41780725177450611770e-1,
                     2.27238449892691845833e-2, 7.74545014278341407640e-4], r) / \
            _poly([1.0, 2.05319162663775882187, 1.67638483018380384940, 6.89767334985100004550e-1,
                   1.48103976427480074590e-1, 1.51986665636164571966e-2, 5.47593808499534494600e-4,
                   1.05075007164441684324e-9], r)
    else:
        r -= 5.0
        val = _poly([6.65790464350110377720, 5.46378491116411436990, 1.78482653991729133580,
                     2.96560571828504891230e-1, 2.65321895265761230930e-2, 1.24266094738807843860e-3,
                     2.71155556874348757815e-5, 2.01033439929228813265e-7], r) / \
            _poly([1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1, 1.48753612908506148525e-2,
                   7.86869131145613259100e-4, 1.84631831751005468180e-5, 1.42151175831644588870e-7,
                   2.04426310338993978564e-15], r)
    return -val if q < 0 else val


def rnorm_std(rs, n):
    """n standard normals as R's default 'Inversion': two uniforms per normal."""
    big = 134217728.0
    out = np.empty(n)
    for k in range(n):
        u1, u2 = unif_rand(rs, 2)
        u = float(int(big * u1)) + u2
        out[k] = qnorm(u / big)
    return out


# ---------------------------------------------------------------- the recipe ---------------
def recipe(z):
    """Predictor and circular outcome (degrees) of the 100 generated values, from rnorm(300)."""
    x = -2.0 + 1.5 * z[:N]
    y1 = 1.1 + 0.3 * x + z[N:2 * N]
    y2 = 2.1 - 0.4 * x + z[2 * N:3 * N]
    return x, np.degrees(np.arctan2(y2, y1))


def tolerances(axes_rows):
    """Tolerance in axis units: TOL_PT pt times the units per pt of each axis calibration."""
    out = {}
    for axis in ("Predictor", "Circular outcome"):
        t = sorted((float(r["tick_pt"]), float(r["tick_label"])) for r in axes_rows if r["axis"] == axis)
        b, _ = np.polyfit([p[0] for p in t], [p[1] for p in t], 1)
        out[axis] = TOL_PT * abs(b)
    return out


def main():
    z = rnorm_std(r_set_seed(SEED), 3 * N)           # rnorm(300) after set.seed(101)
    x, th = recipe(z)
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    assert len(rows) == N - 1, len(rows)
    tol = tolerances(list(csv.DictReader(open(AXES, encoding="utf-8"))))

    out, ok, worst = [], {"Predictor": 0, "Circular outcome": 0}, {"Predictor": 0.0, "Circular outcome": 0.0}
    for r in rows:
        k = int(r["dot"]) - 1
        pos = k if k < SKIPPED else k + 1            # stream position (draw number, 0-based) of this dot
        row = {"dot": r["dot"], "stream_position": pos}
        for axis, gen in (("Predictor", x[pos]), ("Circular outcome", th[pos])):
            pub = float(r[axis])
            d = pub - gen
            ok[axis] += abs(d) <= tol[axis]
            worst[axis] = max(worst[axis], abs(d))
            row[f"{axis}_published"] = r[axis]
            row[f"{axis}_generated"] = repr(float(gen))
            row[f"{axis}_diff"] = "0" if d == 0 else f"{d:.2e}"
        out.append(row)
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    for axis in ok:
        print(f"{axis}: {ok[axis]} of {len(rows)} dots within {tol[axis]:.6f} axis units "
              f"({TOL_PT} pt); largest |published - generated| = {worst[axis]:.6f}")
    tot, n_all = sum(ok.values()), 2 * len(rows)
    print(f"\n{tot} of {n_all} plotted coordinates (Predictor and Circular outcome of {len(rows)} dots) "
          f"within {TOL_PT} pt of set.seed({SEED}) rnorm() draws")
    sys.exit(0 if tot == n_all else 1)


if __name__ == "__main__":
    main()
