# Regenerate the 99 plotted dots of Figure 2 with R's own generator. Base R only; exits non-zero on any mismatch.
# Needs the points CSV and axes.csv written by extract_figure_points.py (committed next to this script).
name <- "Br-J-Math-Stat-Psychol-2017-PMC5811843-10.1111--bmsp.12108-circular-regression-curve.csv"
pts <- read.csv(name, check.names = FALSE, stringsAsFactors = FALSE)
axes <- read.csv("axes.csv", check.names = FALSE, stringsAsFactors = FALSE)
TOL_PT <- 0.0065

set.seed(101)
n <- 100
x  <- rnorm(n, mean = -2, sd = 1.5)
y1 <- 1.1 + 0.3 * x + rnorm(n)
y2 <- 2.1 - 0.4 * x + rnorm(n)
theta <- atan2(y2, y1) * 180 / pi

pos <- ifelse(pts$dot - 1 < 42, pts$dot - 1, pts$dot) + 1      # 1-based draw of each dot; draw 43 is not plotted
tol <- function(axis) {
  a <- axes[axes$axis == axis, ]
  TOL_PT * abs(coef(lm(tick_label ~ tick_pt, a))[2])
}
okx <- abs(pts[["Predictor"]] - x[pos]) <= tol("Predictor")
oky <- abs(pts[["Circular outcome"]] - theta[pos]) <= tol("Circular outcome")
cat(sprintf("Predictor: %d of %d dots within tolerance; largest difference %.6f\n", sum(okx), length(okx),
            max(abs(pts[["Predictor"]] - x[pos]))))
cat(sprintf("Circular outcome: %d of %d dots within tolerance; largest difference %.6f\n", sum(oky), length(oky),
            max(abs(pts[["Circular outcome"]] - theta[pos]))))
tot <- sum(okx) + sum(oky)
cat(sprintf("\n%d of %d plotted coordinates (Predictor and Circular outcome of %d dots) within %g pt of set.seed(101) rnorm() draws\n",
            tot, 2 * nrow(pts), nrow(pts), TOL_PT))
if (tot != 2 * nrow(pts)) quit(status = 1)
