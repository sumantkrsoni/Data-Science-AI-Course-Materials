"""
week6_classification_figures.py -- CIT471 Week 6: classification models figures.

Run with tfenv:
  C:\\Users\\sumant.kumar\\AppData\\Local\\miniconda3\\envs\\tfenv\\python.exe week6_classification_figures.py

Outputs (./figure/):
  fig_voronoi_1nn.png          1-NN decision boundary = Voronoi diagram
  fig_knn_k_choice.png         effect of k on the k-NN decision boundary
  fig_scaling.png              raw vs scaled attributes (distance domination)
  fig_knn_worked_example.png   the solved-example neighborhood of x=(3,2)
  fig_nb_gaussian.png          Gaussian likelihoods of the solved NB example
  fig_logistic_sigmoid.png     the logistic function with annotated points
  fig_three_models.png         k-NN vs Naive Bayes vs Logistic Regression
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRIMARY = "#0c0a82"
ACCENT = "#e63946"
SECONDARY = "#6c757d"
GREEN = "#2a9d8f"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": SECONDARY})

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figure")
os.makedirs(OUT, exist_ok=True)

POS_FACE = PRIMARY
NEG_FACE = ACCENT


def _scatter(ax, X, y, title=None):
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=26, c=POS_FACE,
               edgecolors="white", lw=.6, zorder=3, label="class $+$")
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=30, c=NEG_FACE, marker="s",
               edgecolors="white", lw=.6, zorder=3, label="class $-$")
    if title:
        ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def _regions(ax, predict, xlim, ylim, res=280):
    xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], res),
                         np.linspace(ylim[0], ylim[1], res))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-.5, .5, 1.5],
                colors=[NEG_FACE, POS_FACE], alpha=.10)


# ---------------------------------------------------------------- Voronoi 1-NN
def _clip_cell(poly, a, b):
    """Clip polygon `poly` to the half-plane of points closer to a than b."""
    d = b - a
    c = a @ a - b @ b

    def f(p):
        return 2 * p @ d + c

    out = []
    n = len(poly)
    for i in range(n):
        P, Q = poly[i], poly[(i + 1) % n]
        fP, fQ = f(P), f(Q)
        if fP <= 0:
            out.append(P)
        if (fP < 0 < fQ) or (fQ < 0 < fP):
            t = fP / (fP - fQ)
            out.append(P + t * (Q - P))
    return np.array(out)


def fig_voronoi_1nn():
    pts = np.array([[1.0, 2.2], [0.7, 1.0], [1.6, 2.6], [1.9, 1.7],
                    [3.4, 2.3], [3.8, 1.0], [3.1, 0.6], [4.2, 2.0]])
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    box = np.array([[0., 0.], [5., 0.], [5., 3.2], [0., 3.2]])

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for i, p in enumerate(pts):
        poly = box
        for j in range(len(pts)):
            if j != i:
                poly = _clip_cell(poly, pts[i], pts[j])
        if len(poly):
            ax.fill(poly[:, 0], poly[:, 1],
                    color=POS_FACE if y[i] == 1 else NEG_FACE,
                    alpha=.13, zorder=1)
            ax.plot(np.r_[poly[:, 0], poly[0, 0]],
                    np.r_[poly[:, 1], poly[0, 1]],
                    color=SECONDARY, lw=1.1, zorder=2)

    # highlight one cell border = perpendicular bisector of two adjacent sites
    a, b = pts[0], pts[4]                      # (+) site and (-) site
    mid = (a + b) / 2
    dvec = b - a
    perp = np.array([-dvec[1], dvec[0]]) / np.linalg.norm(dvec)
    p1, p2 = mid - 4 * perp, mid + 4 * perp
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=ACCENT, lw=2.4, zorder=3)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=ACCENT, lw=1.0,
            ls=":", zorder=3)
    ax.annotate("cell border = perpendicular\nbisector of two sites",
                xy=(mid[0] + 0.95 * (1.35 - mid[1]) * perp[0] / perp[1],
                    1.35),
                xytext=(2.45, 0.22), fontsize=8, color=ACCENT,
                arrowprops=dict(arrowstyle="->", color=ACCENT))

    ax.scatter(pts[y == 1, 0], pts[y == 1, 1], s=55, c=POS_FACE, zorder=4,
               edgecolors="white", lw=.6, label="class $+$ site")
    ax.scatter(pts[y == 0, 0], pts[y == 0, 1], s=60, c=NEG_FACE, marker="s",
               zorder=4, edgecolors="white", lw=.6, label="class $-$ site")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 3.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Sample Voronoi diagram: every site owns its cell; "
                 "1-NN copies the cell's class", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_voronoi_1nn.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------- choosing k
def _knn_predict(train, labels, k):
    def predict(G):
        d2 = ((G[:, None, :] - train[None, :, :]) ** 2).sum(-1)
        idx = np.argsort(d2, axis=1)[:, :k]
        return (labels[idx].sum(axis=1) > k / 2).astype(float)
    return predict


def fig_knn_k_choice():
    rng = np.random.default_rng(7)
    pos = rng.normal([1.6, 1.9], .45, (38, 2))
    neg = rng.normal([3.6, 1.1], .45, (38, 2))
    noise = np.array([[3.4, 2.0], [2.0, 0.7], [1.2, 1.0], [3.9, 1.9]])
    ynoise = np.array([0, 1, 1, 0])          # flipped labels = noise
    X = np.vstack([pos, neg, noise])
    y = np.r_[np.ones(38), np.zeros(38), ynoise]

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.5))
    for ax, k in zip(axs, (1, 15)):
        _regions(ax, _knn_predict(X, y, k), (0, 5.4), (0, 3.1))
        _scatter(ax, X, y, f"({'ab'[0] if k == 1 else 'b'})  $k={k}$: " +
                 ("jagged regions --- chases the noise points"
                  if k == 1 else "smooth regions --- stable vote (may over-smooth)"))
        axs[0].annotate("noise point wins",
                        xy=(3.4, 2.0), xytext=(1.9, 2.75), fontsize=8,
                        color=ACCENT,
                        arrowprops=dict(arrowstyle="->", color=ACCENT))
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_knn_k_choice.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------- scaling
def fig_scaling():
    rng = np.random.default_rng(4)
    n = 70
    h1 = rng.normal(1.62, .05, n)
    i1 = rng.normal(620e3, 90e3, n)
    h2 = rng.normal(1.74, .05, n)
    i2 = rng.normal(120e3, 30e3, n)
    H = np.r_[h1, h2]
    I = np.r_[i1, i2]
    c = np.r_[np.ones(n), np.zeros(n)]

    def z(v):
        return (v - v.mean()) / v.std()

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.4))
    axs[0].scatter(I / 1e3, H, s=18, c=np.where(c == 1, POS_FACE, NEG_FACE),
                   alpha=.75, edgecolors="white", lw=.4)
    axs[0].set_xlabel("Income (K\$)   range $\\approx$ 10K -- 1M")
    axs[0].set_ylabel("Height (m)   range 1.5 -- 1.8")
    axs[0].set_title("(a) Raw: income gaps ($10^5$) dwarf height gaps (0.3)\n"
                     "--- Euclidean distance $\\approx$ income only",
                     fontsize=9)
    axs[0].annotate("height variation invisible\non this axis",
                    xy=(650, 1.62), xytext=(300, 1.55), fontsize=8,
                    color=SECONDARY,
                    arrowprops=dict(arrowstyle="->", color=SECONDARY))
    axs[1].scatter(z(I), z(H), s=18, c=np.where(c == 1, POS_FACE, NEG_FACE),
                   alpha=.75, edgecolors="white", lw=.4)
    axs[1].set_xlabel("z-scored income")
    axs[1].set_ylabel("z-scored height")
    axs[1].set_title("(b) After z-score scaling: both attributes contribute,\n"
                     "classes become separable by distance", fontsize=9)
    for ax in axs:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_scaling.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------- solved kNN example picture
def fig_knn_worked_example():
    pts = {(3, 3): 1, (5, 4): 1, (1, 1): 0, (2, 1): 0}
    test = np.array([3.0, 2.0])
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for (px, py), lab in pts.items():
        if lab == 1:
            ax.scatter([px], [py], s=90, c=POS_FACE, zorder=3,
                       edgecolors="white", lw=.8)
        else:
            ax.scatter([px], [py], s=95, c=NEG_FACE, marker="s", zorder=3,
                       edgecolors="white", lw=.8)
    ax.scatter(*test, s=230, c=GREEN, marker="*", zorder=4,
               edgecolors="white", lw=.7, label="test $x=(3,2)$")
    for r, d, lab in ((1.00, "1.00", POS_FACE), (1.41, "1.41", NEG_FACE),
                      (2.24, "2.24", NEG_FACE)):
        ax.add_patch(plt.Circle(test, r, fill=False, ls="--", lw=1.2,
                                color=lab, alpha=.85))
        ax.annotate(f"$d$={d}", xy=(test[0] + r * .72, test[1] + r * .70),
                    fontsize=7.5, color=lab)
    ax.set_xlim(-0.4, 6.4)
    ax.set_ylim(-0.4, 5.0)
    ax.set_aspect("equal")
    ax.set_xticks(range(0, 7))
    ax.set_yticks(range(0, 6))
    ax.grid(alpha=.25, lw=.5)
    ax.set_title("Solved example: the three dashed circles reach the $k{=}3$ "
                 "neighbors\n($+$: 1.00, $-$: 1.41, $-$: 2.24)", fontsize=9)
    ax.scatter([], [], s=60, c=POS_FACE, label="class $+$")
    ax.scatter([], [], s=60, c=NEG_FACE, marker="s", label="class $-$")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_knn_worked_example.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------- NB Gaussian likelihoods
def _gauss(x, mu, var):
    return np.exp(-(x - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)


def fig_nb_gaussian():
    xs = np.linspace(20, 220, 800)
    g_no = _gauss(xs, 110, 2975)
    g_yes = _gauss(xs, 90, 25)
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.4))

    axs[0].plot(xs, g_no, color=SECONDARY, lw=2.2,
                label="Class No: $\\mu=110,\\ \\sigma^2=2975$")
    axs[0].plot(xs, g_yes, color=ACCENT, lw=2.2,
                label="Class Yes: $\\mu=90,\\ \\sigma^2=25$")
    axs[0].axvline(120, color=GREEN, ls="--", lw=1.6)
    axs[0].set_title("(a) Linear scale: the Class-Yes spike at 90K is\n"
                     "invisible at Income = 120K", fontsize=9)
    axs[0].set_xlabel("Taxable Income (K\$)")
    axs[0].set_ylabel("P(Income $|$ class)")
    axs[0].legend(fontsize=7, frameon=False)
    axs[0].annotate("$g(120\\,|\\,$No$)\\approx 0.0072$",
                    xy=(120, _gauss(120, 110, 2975)), xytext=(135, .0125),
                    fontsize=8, color=SECONDARY,
                    arrowprops=dict(arrowstyle="->", color=SECONDARY))

    axs[1].plot(xs, g_no, color=SECONDARY, lw=2.2)
    axs[1].plot(xs, g_yes, color=ACCENT, lw=2.2)
    axs[1].axvline(120, color=GREEN, ls="--", lw=1.6)
    axs[1].set_yscale("log")
    axs[1].set_ylim(1e-13, 1)
    axs[1].set_title("(b) Log scale: at 120K the Yes likelihood is\n"
                     "$\\approx 1.2\\times10^{-9}$ --- tiny, but not zero",
                     fontsize=9)
    axs[1].set_xlabel("Taxable Income (K\$)")
    axs[1].annotate("$1.2\\times10^{-9}$", xy=(120, 1.2e-9),
                    xytext=(140, 1e-7), fontsize=8, color=ACCENT,
                    arrowprops=dict(arrowstyle="->", color=ACCENT))
    for ax in axs:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_nb_gaussian.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------- sigmoid
def fig_logistic_sigmoid():
    t = np.linspace(-6, 6, 400)
    f = 1 / (1 + np.exp(-t))
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    ax.plot(t, f, color=PRIMARY, lw=2.4)
    ax.axhline(1, color=SECONDARY, ls=":", lw=1.2)
    ax.axhline(0, color=SECONDARY, ls=":", lw=1.2)
    ax.axhline(.5, color=SECONDARY, ls="--", lw=1.1)
    marks = [(0, .5, "boundary\n$w\\cdot x=0 \\Rightarrow 0.5$", SECONDARY),
             (3, 1 / (1 + np.exp(-3)),
              "Exercise 3: $w\\cdot x=3$\n$\\Rightarrow P\\approx0.95$", GREEN),
             (-2, 1 / (1 + np.exp(2)),
              "$w\\cdot x<0$: closer to $C_-$", ACCENT)]
    for x0, y0, s, col in marks:
        ax.scatter([x0], [y0], s=46, c=col, zorder=4, edgecolors="white", lw=.8)
        ax.annotate(s, xy=(x0, y0), xytext=(x0 + .45, y0 - .16),
                    fontsize=7.6, color=col)
    ax.set_xlabel("$t = w \\cdot x$   (log-odds of the positive class)")
    ax.set_ylabel("$f(t)$")
    ax.set_title("The logistic function "
                 "$P(C_+\\,|\\,x)=1/(1+e^{-w\\cdot x})$ squashes the linear "
                 "score into $[0,1]$", fontsize=9)
    ax.set_ylim(-.06, 1.08)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_logistic_sigmoid.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------- three models on one dataset
def fig_three_models():
    rng = np.random.default_rng(21)
    n = 90
    t1 = rng.uniform(0, np.pi, n)
    t2 = rng.uniform(0, np.pi, n)
    p1 = np.c_[np.cos(t1), np.sin(t1)] + rng.normal(0, .18, (n, 2))
    p2 = np.c_[1 - np.cos(t2), .45 - np.sin(t2)] + rng.normal(0, .18, (n, 2))
    X = np.vstack([p1, p2])
    y = np.r_[np.ones(n), np.zeros(n)]
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd

    def knn(G, k=5):
        d2 = ((G[:, None, :] - Xs[None, :, :]) ** 2).sum(-1)
        idx = np.argsort(d2, axis=1)[:, :k]
        return (y[idx].sum(1) > k / 2).astype(float)

    def nb(G):
        lp = []
        for c in (0, 1):
            Xc = Xs[y == c]
            m, v = Xc.mean(0), Xc.var(0) + 1e-6
            logp = (-.5 * ((G[:, None, :] - m) ** 2 / v).sum(-1)
                    - .5 * np.log(v).sum()
                    + np.log((y == c).mean()))
            lp.append(logp)
        return (lp[1] > lp[0]).astype(float)

    def lr(G, iters=6000, rate=.6):
        Xd = np.c_[Xs, np.ones(len(Xs))]
        w = np.zeros(Xd.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-Xd @ w))
            w -= rate * (Xd.T @ (p - y) / len(y) + .002 * w)
        Gd = np.c_[G, np.ones(len(G))]
        return (1 / (1 + np.exp(-Gd @ w)) > .5).astype(float)

    preds = [("k-NN ($k{=}5$): flexible, wiggly --- needs scaling", knn),
             ("NaÃ¯ve Bayes: smooth, feature-independent ellipses", nb),
             ("Logistic Regression: one straight boundary", lr)]

    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.6))
    for ax, (title, model) in zip(axs, preds):
        _regions(ax, model, (-2.6, 2.9), (-2.1, 2.4))
        _scatter(ax, Xs, y, title)
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Same data, three classifiers (CLO2): geometry of the "
                 "decision boundary differs", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(os.path.join(OUT, "fig_three_models.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------- instance-based idea
def fig_instance_based():
    pts = np.array([[1.0, 2.2], [0.8, 1.0], [1.8, 2.6],
                    [3.2, 1.9], [3.8, 0.8], [2.9, 0.7]])
    y = np.array([1, 1, 1, 0, 0, 0])
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.2))
    for ax in axs:
        ax.scatter(pts[y == 1, 0], pts[y == 1, 1], s=70, c=POS_FACE,
                   edgecolors="white", lw=.7, zorder=3)
        ax.scatter(pts[y == 0, 0], pts[y == 0, 1], s=75, c=NEG_FACE,
                   marker="s", edgecolors="white", lw=.7, zorder=3)
        ax.set_xlim(0, 4.9)
        ax.set_ylim(0, 3.4)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # (a) rote learner: exact-match lookup only
    ax = axs[0]
    ax.scatter([2.3], [3.0], marker="*", s=270, c=GREEN, zorder=4,
               edgecolors="white", lw=.7)
    ax.annotate("new query: matches no stored\nrecord $\\Rightarrow$ cannot "
                "classify", xy=(2.3, 3.0), xytext=(0.15, 2.85), fontsize=8,
                color=SECONDARY,
                arrowprops=dict(arrowstyle="->", color=SECONDARY))
    ax.scatter([3.2], [1.9], marker="*", s=250, c=GREEN, zorder=5,
               edgecolors="white", lw=.8)
    ax.annotate("exact match $\\Rightarrow$\nreplay stored label",
                xy=(3.2, 1.9), xytext=(3.55, 2.45), fontsize=8, color=GREEN,
                arrowprops=dict(arrowstyle="->", color=GREEN))
    ax.set_title("(a) Rote learner: memorize everything,\n"
                 "answer only on an exact match", fontsize=9)

    # (b) nearest neighbor: classify from the closest record
    ax = axs[1]
    q = np.array([2.05, 1.55])
    d2 = ((pts - q) ** 2).sum(1)
    nidx = int(np.argmin(d2))
    ax.scatter(*q, marker="*", s=270, c=GREEN, zorder=4,
               edgecolors="white", lw=.7)
    ax.add_patch(plt.Circle(q, np.sqrt(d2[nidx]), fill=False, ls="--",
                            lw=1.3, color=GREEN, alpha=.9))
    ax.plot([q[0], pts[nidx, 0]], [q[1], pts[nidx, 1]],
            color=SECONDARY, lw=1.2, ls=":")
    ax.annotate("nearest stored record wins\n$\\Rightarrow$ predict its "
                "label ($+$)", xy=(pts[nidx, 0], pts[nidx, 1]),
                xytext=(0.15, 3.05), fontsize=8, color=PRIMARY,
                arrowprops=dict(arrowstyle="->", color=PRIMARY))
    ax.set_title("(b) Nearest neighbor: predict from the\n"
                 "closest stored record --- works anywhere", fontsize=9)

    axs[0].scatter([], [], s=55, c=POS_FACE, label="class $+$")
    axs[0].scatter([], [], s=55, c=NEG_FACE, marker="s", label="class $-$")
    axs[0].scatter([], [], s=110, c=GREEN, marker="*", label="query record")
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_instance_based.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------- kd-tree step figure
def fig_kdtree_steps():
    rng = np.random.default_rng(3)
    pts = rng.uniform([0.35, 0.35], [5.65, 5.65], (15, 2))
    lines_by_depth = {0: [], 1: [], 2: []}
    leaves = []

    def rec(idxs, bounds, depth):
        x0, x1, y0, y1 = bounds
        if len(idxs) <= 1 or depth > 2:
            leaves.append(bounds)
            return
        axis = depth % 2                       # 0 -> x, 1 -> y (alternating)
        order = idxs[np.argsort(pts[idxs, axis])]
        k = len(order) // 2
        med = pts[order[k], axis]              # split at the median point
        if axis == 0:
            lines_by_depth[depth].append((med, med, y0, y1))
            rec(order[:k], (x0, med, y0, y1), depth + 1)
            rec(order[k:], (med, x1, y0, y1), depth + 1)
        else:
            lines_by_depth[depth].append((x0, x1, med, med))
            rec(order[:k], (x0, x1, y0, med), depth + 1)
            rec(order[k:], (x0, x1, med, y1), depth + 1)

    rec(np.arange(len(pts)), (0.0, 6.0, 0.0, 6.0), 0)

    titles = ["(a) the stored points",
              "(b) split 1 (root): $x$ = median",
              "(c) split 2: both children on $y$",
              "(d) split 3: on $x$ --- recurse to $\\approx$1 point/leaf"]
    styles = {0: dict(color=PRIMARY, lw=2.2, ls="-"),
              1: dict(color=GREEN, lw=1.8, ls="-"),
              2: dict(color=ACCENT, lw=1.5, ls="--")}
    fig, axs = plt.subplots(1, 4, figsize=(12.8, 3.5))
    for ax, title in zip(axs, titles):
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=8.5)
        ax.scatter(pts[:, 0], pts[:, 1], s=22, c=Text if False else "#212529",
                   zorder=3)
    shown = {0: False, 1: False, 2: False}
    for ax, upto in zip(axs[1:], (0, 1, 2)):
        for d in range(upto + 1):
            for (lx0, lx1, ly0, ly1) in lines_by_depth[d]:
                ax.plot([lx0, lx1], [ly0, ly1], zorder=2, **styles[d])
    # shade the final leaf regions in the last panel
    for i, (x0, x1, y0, y1) in enumerate(leaves):
        axs[3].fill([x0, x1, x1, x0], [y0, y0, y1, y1],
                    color=SECONDARY, alpha=.10 if i % 2 else .05, zorder=0)
    fig.suptitle("kd-tree construction: recursive alternating median splits "
                 "(Binary Space Partitioning)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(os.path.join(OUT, "fig_kdtree_steps.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------- kd-tree as a binary tree
def fig_kdtree_tree():
    rng = np.random.default_rng(3)                 # same points as the
    pts = rng.uniform([0.35, 0.35], [5.65, 5.65], (15, 2))  # steps figure
    depth_colors = {0: PRIMARY, 1: GREEN, 2: ACCENT}
    nodes = {}
    counter = [0]

    def rec(idxs, depth):
        nid = counter[0]
        counter[0] += 1
        if len(idxs) <= 1 or depth > 2:
            nodes[nid] = dict(depth=depth, kind="leaf",
                              label=f"{len(idxs)} pt" +
                                    ("s" if len(idxs) != 1 else ""),
                              children=[])
            return nid
        axis = depth % 2
        order = idxs[np.argsort(pts[idxs, axis])]
        k = len(order) // 2
        med = pts[order[k], axis]
        lbl = ("$x<%.2f$" if axis == 0 else "$y<%.2f$") % med
        left = rec(order[:k], depth + 1)
        right = rec(order[k:], depth + 1)
        nodes[nid] = dict(depth=depth, kind="split", label=lbl,
                          children=[left, right])
        return nid

    root = rec(np.arange(len(pts)), 0)

    pos, next_x = {}, [0.0]
    max_depth = 3

    def assign(nid):
        node = nodes[nid]
        if not node["children"]:
            pos[nid] = (next_x[0], 0.0)
            next_x[0] += 1
        else:
            for c in node["children"]:
                assign(c)
            cx = sum(pos[c][0] for c in node["children"]) / 2
            pos[nid] = (cx, max_depth - node["depth"])

    assign(root)

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for nid, node in nodes.items():
        if node["children"]:
            for edge_lbl, c in zip(("<", "$\\geq$"), node["children"]):
                x0, y0 = pos[nid]
                x1, y1 = pos[c]
                ax.plot([x0, x1], [y0, y1], color=SECONDARY, lw=1.2,
                        zorder=1)
                ax.text((x0 + x1) / 2 + (0.12 if x1 > x0 else -0.12),
                        (y0 + y1) / 2, edge_lbl, fontsize=6.5,
                        color=SECONDARY, ha="center", va="center",
                        zorder=2,
                        bbox=dict(boxstyle="round,pad=0.1",
                                  fc="white", ec="none", alpha=.85))
    for nid, node in nodes.items():
        x, y = pos[nid]
        if node["kind"] == "leaf":
            ax.text(x, y, node["label"], fontsize=7, ha="center",
                    va="center", zorder=3, color="#212529",
                    bbox=dict(boxstyle="round,pad=0.32", fc="#e9ecef",
                              ec=SECONDARY, lw=1.0))
        else:
            ax.text(x, y, node["label"], fontsize=7.5, ha="center",
                    va="center", zorder=3, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.32",
                              fc=depth_colors[node["depth"]], ec="none"))
    ax.set_xlim(-0.6, next_x[0] - 0.4)
    ax.set_ylim(-0.7, max_depth + 0.7)
    ax.axis("off")
    ax.set_title("The same kd-tree as a binary tree: internal node = "
                 "median split, leaf = region", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_kdtree_tree.png"), dpi=200)
    plt.close(fig)


# ------------------------------------- classification via regression figure
def fig_classification_regression():
    rng = np.random.default_rng(9)
    n = 30
    X = np.r_[rng.normal(2.2, 0.75, n), rng.normal(5.2, 0.85, n)]
    y = np.r_[np.zeros(n), np.ones(n)]

    slope, icpt = np.polyfit(X, y, 1)              # least-squares line

    mu, sd = X.mean(), X.std()                     # tiny logistic fit (GD)
    Xs = (X - mu) / sd
    w, b0 = 0.0, 0.0
    for _ in range(6000):
        p = 1 / (1 + np.exp(-(w * Xs + b0)))
        w -= 0.5 * ((p - y) * Xs).mean()
        b0 -= 0.5 * (p - y).mean()

    xs = np.linspace(0, 8, 300)
    sig = 1 / (1 + np.exp(-(w * (xs - mu) / sd + b0)))
    x_boundary = mu + sd * (-b0 / w)               # P = 0.5 crossing

    fig, axs = plt.subplots(1, 2, figsize=(11.2, 3.6), sharey=True)
    for ax in axs:
        ax.axhline(0, color=SECONDARY, ls=":", lw=1.1)
        ax.axhline(1, color=SECONDARY, ls=":", lw=1.1)
        ax.axhline(.5, color=GREEN, ls="--", lw=1.2)
        ax.scatter(X[y == 0], y[y == 0], s=24, c=PRIMARY, alpha=.8,
                   edgecolors="white", lw=.4, zorder=3, label="class 0")
        ax.scatter(X[y == 1], y[y == 1], s=24, c=ACCENT, alpha=.8,
                   edgecolors="white", lw=.4, zorder=3, label="class 1")
        ax.set_xlabel("feature $x$")
        ax.set_ylim(-0.85, 1.85)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=7)

    axs[0].plot(xs, slope * xs + icpt, color="#212529", lw=2.2, zorder=2)
    axs[0].annotate("``probability'' $<0$!", xy=(0.55, slope * 0.55 + icpt),
                    xytext=(0.2, -0.62), fontsize=8, color=ACCENT,
                    arrowprops=dict(arrowstyle="->", color=ACCENT))
    axs[0].annotate("``probability'' $>1$!", xy=(7.6, slope * 7.6 + icpt),
                    xytext=(5.15, 1.52), fontsize=8, color=ACCENT,
                    arrowprops=dict(arrowstyle="->", color=ACCENT))
    axs[0].set_title("(a) Linear regression ($\\hat{y}=wx$): the fit leaves "
                     "the interval $[0,1]$", fontsize=9)

    axs[1].plot(xs, sig, color=PRIMARY, lw=2.4, zorder=2)
    axs[1].axvline(x_boundary, color=GREEN, lw=1.4)
    axs[1].annotate("decision boundary\n$P=0.5$", xy=(x_boundary, 0.5),
                    xytext=(x_boundary - 3.0, 1.28), fontsize=8,
                    color=GREEN,
                    arrowprops=dict(arrowstyle="->", color=GREEN))
    axs[1].set_title("(b) Logistic regression: squashed into $[0,1]$",
                     fontsize=9)

    axs[0].set_ylabel("target / probability")
    axs[0].legend(fontsize=7, frameon=False, loc="center left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_classification_regression.png"),
                dpi=200)
    plt.close(fig)


# ------------------------------------------------- Bayes framework concept
def fig_bayes_framework():
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 3.5),
                            gridspec_kw={"width_ratios": [1, 1.5]})

    # ---- (a) joint probability table from the 10-record dataset
    ax = axs[0]
    ax.set_xlim(0, 4.6)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    cw, ch, x0, y0 = 1.5, 0.6, 1.55, 0.85
    heads = ["Refund = Yes", "Refund = No"]
    rows = [("Evade = Yes  ($P(C){=}0.3$)", [0.00, 0.30]),
            ("Evade = No  ($P(C){=}0.7$)", [0.30, 0.40])]
    for j, h in enumerate(heads):
        ax.text(x0 + cw * (j + .5), y0 + 2 * ch + .12, h, fontsize=8,
                ha="center", va="center", color=PRIMARY, fontweight="bold")
    for i, (lbl, vals) in enumerate(rows):
        yy = y0 + (1 - i) * ch
        ax.text(x0 - .08, yy + ch / 2, lbl, fontsize=7.6, ha="right",
                va="center")
        for j, v in enumerate(vals):
            ax.add_patch(plt.Rectangle((x0 + j * cw, yy), cw, ch,
                                       fc=PRIMARY if i else ACCENT,
                                       alpha=.10, ec=SECONDARY, lw=1.0))
            ax.text(x0 + cw * (j + .5), yy + ch / 2, f"{v:.2f}",
                    fontsize=9, ha="center", va="center")
        ax.text(x0 + 2 * cw + .1, yy + ch / 2, "row sum = prior",
                fontsize=7, ha="left", va="center", color=SECONDARY)
    ax.text(x0 + cw, y0 - .18, "$P(A)$:  0.30", fontsize=7.6, ha="center",
            color=GREEN)
    ax.text(x0 + 1.5 * cw, y0 - .18, "0.70", fontsize=7.6, ha="center",
            color=GREEN)
    ax.text(2.3, 2.5, "(a) Joint table: every cell is $P(A{=}a, C{=}c) = "
            "P(A{=}a\\,|\\,C{=}c)\\,P(C{=}c)$", fontsize=8.5, ha="center")

    # ---- (b) Bayes theorem as a recipe
    ax = axs[1]
    ax.set_xlim(-0.1, 6.6)
    ax.set_ylim(-0.6, 1.5)
    ax.axis("off")

    def box(x, y, s, fc, ec="none", tc="#212529"):
        ax.text(x, y, s, fontsize=8.2, ha="center", va="center", zorder=3,
                color=tc,
                bbox=dict(boxstyle="round,pad=0.42", fc=fc, ec=ec, lw=1.2))

    def arrow(p, q, lbl=None, lx=0, ly=0.14):
        ax.annotate("", xy=q, xytext=p, zorder=2,
                    arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#495057"))
        if lbl:
            ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, lbl,
                    fontsize=9, ha="center", color="#495057")

    box(0.85, 1.12, "Prior  $P(C)$\n(e.g., 0.3 / 0.7)", "#2a9d8f22", GREEN)
    box(0.85, 0.10, "Likelihood  $P(A\\,|\\,C)$\n(from training counts)",
        "#0c0a8218", PRIMARY)
    box(3.30, 0.62, "Joint\n$P(A,C)$", "#fff3cd", "#b8860b")
    box(3.30, -0.38, "Evidence\n$P(A)=\\sum_C P(A,C)$", "#e9ecef", SECONDARY)
    box(5.65, 0.62, "Posterior\n$P(C\\,|\\,A)$", GREEN, tc="white")
    arrow((1.75, 1.10), (2.55, 0.80), "$\\times$")
    arrow((1.75, 0.16), (2.55, 0.46))
    arrow((4.18, 0.62), (4.95, 0.62), "$\\div$", 0, 0.16)
    arrow((3.30, -0.16), (4.55, 0.50))
    ax.text(3.3, 1.32, "(b) Bayes' theorem as a recipe:  "
            "$P(C\\,|\\,A) = P(A\\,|\\,C)\\,P(C)\\,/\\,P(A)$",
            fontsize=8.5, ha="center")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_bayes_framework.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------ big picture: four algorithms
def _gini(p):
    return 1 - p * p - (1 - p) * (1 - p)


def _best_split(X, y):
    n = len(y)
    base = _gini(y.mean())
    best = None
    for axis in (0, 1):
        order = np.argsort(X[:, axis])
        xs, ys = X[order, axis], y[order]
        for i in range(1, n):
            if xs[i] == xs[i - 1]:
                continue
            thr = (xs[i] + xs[i - 1]) / 2
            gl = _gini(ys[:i].mean())
            gr = _gini(ys[i:].mean())
            gain = base - (i / n) * gl - ((n - i) / n) * gr
            if best is None or gain > best[0]:
                best = (gain, axis, thr)
    return best


def _build_tree(X, y, depth=0, max_depth=2, min_leaf=6):
    if depth >= max_depth or len(y) <= min_leaf or y.min() == y.max():
        return ("leaf", 1.0 if y.mean() >= 0.5 else 0.0)
    _, axis, thr = _best_split(X, y)
    mask = X[:, axis] <= thr
    if mask.all() or (~mask).all():
        return ("leaf", 1.0 if y.mean() >= 0.5 else 0.0)
    left = _build_tree(X[mask], y[mask], depth + 1, max_depth, min_leaf)
    right = _build_tree(X[~mask], y[~mask], depth + 1, max_depth, min_leaf)
    return ("node", axis, thr, left, right)


def _tree_eval(tree, pt):
    while tree[0] == "node":
        _, axis, thr, left, right = tree
        tree = left if pt[axis] <= thr else right
    return tree[1]


def fig_four_models():
    rng = np.random.default_rng(11)
    low = np.c_[rng.normal(9, 2.2, 55), rng.normal(2.2, 0.7, 55)]
    high = np.c_[rng.normal(16, 2.6, 55), rng.normal(4.2, 0.9, 55)]
    X = np.vstack([low, high])
    y = np.r_[np.zeros(55), np.ones(55)]
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd

    def knn(G, k=5):
        Gs = (G - mu) / sd
        d2 = ((Gs[:, None, :] - Xs[None, :, :]) ** 2).sum(-1)
        idx = np.argsort(d2, axis=1)[:, :k]
        return (y[idx].sum(1) > k / 2).astype(float)

    def nb(G):
        Gs = (G - mu) / sd
        lp = []
        for c in (0, 1):
            Xc = Xs[y == c]
            m, v = Xc.mean(0), Xc.var(0) + 1e-6
            lp.append(-.5 * ((Gs[:, None, :] - m) ** 2 / v).sum(-1)
                      - .5 * np.log(v).sum() + np.log((y == c).mean()))
        return (lp[1] > lp[0]).astype(float)

    def lr(G, iters=6000, rate=.6):
        Gs = (G - mu) / sd
        Xd = np.c_[Xs, np.ones(len(Xs))]
        w = np.zeros(Xd.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-Xd @ w))
            w -= rate * (Xd.T @ (p - y) / len(y) + .002 * w)
        Gd = np.c_[Gs, np.ones(len(G))]
        return (1 / (1 + np.exp(-Gd @ w)) > .5).astype(float)

    tree = _build_tree(X, y)

    def dt(G):
        return np.array([_tree_eval(tree, p) for p in G])

    titles = ["(a) Decision Tree: \"follow branches of attribute tests\"",
              "(b) $k$-NN: \"look at similar previous examples\"",
              "(c) Na\u00efve Bayes: \"which class is most probable?\"",
              "(d) Logistic Regr.: \"probability from a linear boundary\""]
    models = [dt, knn, nb, lr]

    fig, axs = plt.subplots(1, 4, figsize=(12.8, 3.2))
    for ax, title, model in zip(axs, titles, models):
        _regions(ax, model, (5, 24), (0, 7))
        ax.scatter(X[y == 0, 0], X[y == 0, 1], s=14, c=PRIMARY, alpha=.8,
                   edgecolors="white", lw=.3, zorder=3)
        ax.scatter(X[y == 1, 0], X[y == 1, 1], s=16, c=NEG_FACE, alpha=.8,
                   edgecolors="white", lw=.3, zorder=3)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("avg daily kWh", fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
    axs[0].set_ylabel("household size", fontsize=7.5)
    fig.suptitle("One problem --- High vs Low energy consumers --- four "
                 "ways to reach the same kind of answer", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(os.path.join(OUT, "fig_four_models.png"), dpi=200)
    plt.close(fig)


# ------------------------------------ curse of dimensionality figure
def fig_euclidean_highdim():
    rng = np.random.default_rng(2)
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 3.5),
                            gridspec_kw={"width_ratios": [1.1, 1]})

    # ---- (a) pairwise distances concentrate as d grows
    ax = axs[0]
    n = 300
    for d, col in zip((2, 10, 100, 1000), (PRIMARY, GREEN, SECONDARY, ACCENT)):
        pts = rng.uniform(0, 1, (n, d))
        sq = (pts ** 2).sum(1)
        d2m = sq[:, None] + sq[None, :] - 2.0 * (pts @ pts.T)
        np.maximum(d2m, 0, out=d2m)
        iu = np.triu_indices(n, 1)
        dists = np.sqrt(d2m[iu])
        rel = dists / np.sqrt(d / 6.0)          # align the centres at ~1
        contrast = (rel.max() - rel.min()) / rel.mean()
        ax.hist(rel, bins=70, density=True, histtype="step", lw=1.9,
                color=col, label=f"d = {d}:  contrast $\\approx$ {contrast:.2f}")
    ax.set_xlabel("pairwise Euclidean distance $/\\sqrt{d/6}$")
    ax.set_ylabel("density")
    ax.set_title("(a) Distances concentrate: nearest $\\approx$ farthest",
                 fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_xlim(0, 2.2)
    ax.tick_params(labelsize=7)

    # ---- (b) the 12-bit counter-example
    ax = axs[1]
    ax.set_xlim(-0.2, 8.6)
    ax.set_ylim(0.3, 4.0)
    ax.axis("off")
    cell, x0 = 0.42, 0.75
    vecs = [("$x$",   [1] * 11 + [0], 11, 3.25),
            ("$y$",   [1] * 12,        11, 2.70),
            ("$x'$",  [1] + [0] * 11,   0, 1.65),
            ("$y'$",  [0] * 11 + [1],   0, 1.10)]
    for lbl, bits, diff_idx, yy in vecs:
        ax.text(x0 - 0.18, yy + cell / 2, lbl, fontsize=9, ha="right",
                va="center")
        for j, b in enumerate(bits):
            face = PRIMARY if (b == 1 and j != diff_idx) else (
                ACCENT if b == 1 else "white")
            ax.add_patch(plt.Rectangle((x0 + j * cell, yy), cell, cell,
                                       fc=face, ec=SECONDARY, lw=.7))
            ax.text(x0 + j * cell + cell / 2, yy + cell / 2, str(b),
                    fontsize=6, ha="center", va="center",
                    color="white" if face != "white" else "#212529")
    ax.annotate("", xy=(x0 + 12 * cell + 0.25, 2.70 + cell),
                xytext=(x0 + 12 * cell + 0.25, 2.70),
                arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=1.4))
    ax.text(x0 + 12 * cell + 0.38, 2.70 + cell / 2,
            "$d(x, y) = 1.4142$", fontsize=8.5, color=ACCENT, va="center")
    ax.annotate("", xy=(x0 + 12 * cell + 0.25, 1.65 + cell),
                xytext=(x0 + 12 * cell + 0.25, 1.65),
                arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=1.4))
    ax.text(x0 + 12 * cell + 0.38, 1.65 + cell / 2,
            "$d(x', y') = 1.4142$", fontsize=8.5, color=ACCENT, va="center")
    ax.text(4.1, 0.5,
            "$x, y$ share 11 of 12 bits;  $x', y'$ share none ---\n"
            "Euclidean distance cannot tell the difference",
            fontsize=8, ha="center", color=SECONDARY)
    ax.set_title("(b) Same distance, totally different overlap",
                 fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_euclidean_highdim.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_voronoi_1nn()
    fig_knn_k_choice()
    fig_scaling()
    fig_knn_worked_example()
    fig_nb_gaussian()
    fig_logistic_sigmoid()
    fig_three_models()
    fig_instance_based()
    fig_kdtree_steps()
    fig_kdtree_tree()
    fig_classification_regression()
    fig_bayes_framework()
    fig_four_models()
    fig_euclidean_highdim()
    print("figures written to", OUT)

