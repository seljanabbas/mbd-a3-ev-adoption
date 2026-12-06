"""Slide figures for the Amsterdam EV briefing, in the POLDER style.

    python slide_figures.py          (or section 7 of the notebook)

Draws the 13 slide figures into figures/slides/ (PNG and SVG). They use the
cached results of the notebook (results/part1_complete_graph.csv,
part2_success_curves.csv, part3_policy_sweep.csv) and the model in ev_model.py
for the network snapshots (slides 1 and 8) and the untreated trap runs (slide 10).
Run the notebook first, so that results/ exists.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from ev_model import Network, payoffs, imitate, simulate, rng_for, make_graph, N, PARAMS
from plot_utils import check_figure

HERE = Path(__file__).parent
STYLE = HERE / "polder.mplstyle"
RESULTS = HERE / "results"
RC = {
    "font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlecolor": "#006661",
    "savefig.dpi": 220, "figure.dpi": 100, "axes.labelcolor": "#222222",
}
C = dict(ev="#00A39B", ice="#C9CED6", ink="#222222", slate="#5F6B7A", er="#0A4D9E", ba="#E8633A",
         sub="#E6A700", shock="#6A4C93", charge="#006661", edge="#D5D9DF")
SEQ = LinearSegmentedColormap.from_list("polder_seq", ["#F2F7F7", "#7FD1CC", "#00A39B", "#006661"])
OUT = HERE / "figures" / "slides"
MIN_FONT = 12


def save(fig, name, check=True):
    for ax in fig.axes:
        if not ax.axison:
            ax.set_xticks([]); ax.set_yticks([])
    if check:
        check_figure(fig, min_font=MIN_FONT)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)
    print("saved", name)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def states(net, X0, I0, rng, rounds, subsidy=None, shock=None):
    """Strategy vector at every round (same rules as simulate)."""
    a0, b, beta, g = PARAMS["a0"], PARAMS["b"], PARAMS["beta_I"], PARAMS["g_I"]
    s = np.zeros(net.n)
    s[rng.choice(net.n, size=int(round(X0 * net.n)), replace=False)] = 1
    I, out = I0, [s.copy()]
    for t in range(rounds):
        if shock is not None and t == shock[1]:
            I = min(1.0, I + shock[0])
        da = subsidy[0] if (subsidy is not None and subsidy[1] <= t < subsidy[2]) else 0.0
        s = imitate(s, payoffs(s, net, a0 + da + beta * I, b), net)
        I = min(1.0, max(0.0, I + g * (s.mean() - I)))
        out.append(s.copy())
    return out


def draw_net(ax, G, pos, s, k):
    nodes = list(G.nodes())
    xy = np.array([pos[v] for v in nodes])
    for u, v in G.edges():
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=C["edge"], lw=0.4, alpha=0.5, zorder=1)
    ax.scatter(xy[:, 0], xy[:, 1], s=8 + 3.2 * k, c=[C["ev"] if x else C["ice"] for x in s],
               edgecolors="white", linewidths=0.4, zorder=2)
    ax.set_axis_off()
    ax._skip_overlap_check = True


# ---------------------------------------------------------------- shared network runs (slides 1 and 8)
def pick_network_pair():
    """One BA network from the Part 2 ensemble, two starting draws: one that tips, one that freezes."""
    for r in range(200):
        G = make_graph("BA", r)
        net = Network(G)
        tip = frz = None
        for j in range(40):
            S = states(net, 0.35, 0.30, rng_for(9, r, j), 12)
            X = [x.mean() for x in S]
            if tip is None and X[-1] == 1.0 and X[3] < 0.9:
                tip = (j, S)
            if frz is None and X[-1] < 0.3 and X[2] == X[-1]:
                frz = (j, S)
            if tip and frz:
                return G, net, tip, frz, r
    raise RuntimeError("no pair found")


def fig_network_pair():
    G, net, tip, frz, r = pick_network_pair()
    pos = nx.spring_layout(G, seed=4, iterations=300, k=0.12)
    rounds = [0, 1, 3, 10]
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.2))
    for row, (label, (_, S)) in enumerate([("Tips", tip), ("Freezes", frz)]):
        for col, t in enumerate(rounds):
            ax = axes[row, col]
            draw_net(ax, G, pos, S[t], net.k)
            ax.set_title(f"Round {t}" if row == 0 else "", loc="center", fontsize=14)
            ax.text(0.5, -0.04, f"{S[t].mean():.0%} EV", transform=ax.transAxes, ha="center", va="top",
                    fontsize=14, color=C["ink"])
        axes[row, 0].text(-0.12, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, ha="center",
                          va="center", fontsize=15, fontweight="bold", color="#006661")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C["ev"], ms=10, label="EV driver"),
                        Line2D([], [], marker="o", ls="", color=C["ice"], ms=10, label="Petrol driver"),
                        Line2D([], [], marker="o", ls="", mfc="none", mec=C["slate"], ms=16,
                               label="Larger dot = more contacts")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.12, hspace=0.25, wspace=0.05)
    save(fig, "fig08_network_snapshots")

    # Title visual: the tipping run mid-cascade, no labels
    fig, ax = plt.subplots(figsize=(8, 6))
    draw_net(ax, G, pos, tip[1][2], net.k)
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "fig01_title_network", check=False)
    return r, tip[0], frz[0]


# ---------------------------------------------------------------- slide 2: the feedback loop
def fig_loop():
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.set_axis_off(); ax._skip_overlap_check = True
    for x, label, col in [(0.6, "EV drivers", C["ev"]), (6.4, "Public charging", C["charge"])]:
        ax.add_patch(FancyBboxPatch((x, 2.3), 3.0, 1.4, boxstyle="round,pad=0.02,rounding_size=0.25",
                                    fc="white", ec=col, lw=2.5))
        ax.text(x + 1.5, 3.0, label, ha="center", va="center", fontsize=17, fontweight="bold", color=col)
    ax.add_patch(FancyArrowPatch((3.7, 3.9), (6.3, 3.9), connectionstyle="arc3,rad=-0.45",
                                 arrowstyle="-|>", mutation_scale=22, lw=2, color=C["slate"]))
    ax.add_patch(FancyArrowPatch((6.3, 2.1), (3.7, 2.1), connectionstyle="arc3,rad=-0.45",
                                 arrowstyle="-|>", mutation_scale=22, lw=2, color=C["slate"]))
    ax.text(5.0, 5.35, "Use justifies new chargers", ha="center", fontsize=15, color=C["ink"])
    ax.text(5.0, 0.45, "Nearby chargers make an EV worth buying", ha="center", fontsize=15, color=C["ink"])
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "fig02_feedback_loop")


# ---------------------------------------------------------------- slide 3: the research process
def fig_process():
    stages = [("Question", "slide 2"), ("Model", "slides 4 to 5"), ("Benchmark", "slides 6 to 7"),
              ("Networks", "slides 8 to 9"), ("Policy test", "slides 10 to 12"), ("Advice", "slide 13")]
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3.4); ax.set_axis_off(); ax._skip_overlap_check = True
    w, gap = 1.62, 0.33
    for i, (name, sl) in enumerate(stages):
        x = 0.1 + i * (w + gap)
        core = name in ("Model", "Benchmark", "Networks", "Policy test")
        ax.add_patch(FancyBboxPatch((x, 1.5), w, 1.1, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc="#E6F6F5" if core else "white", ec=C["charge"], lw=2))
        ax.text(x + w / 2, 2.05, name, ha="center", va="center", fontsize=15, fontweight="bold", color=C["charge"])
        ax.text(x + w / 2, 1.15, sl, ha="center", va="center", fontsize=13, color=C["slate"])
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + w + gap - 0.03, 2.05), xytext=(x + w + 0.03, 2.05),
                        arrowprops=dict(arrowstyle="-|>", color=C["slate"], lw=1.6))
    x0, x1 = 0.1 + (w + gap), 0.1 + 4 * (w + gap) + w
    ax.plot([x0, x1], [0.55, 0.55], color=C["charge"], lw=1.5)
    ax.text((x0 + x1) / 2, 0.15, "Simulation model, checked against the course's Mesa implementation",
            ha="center", va="center", fontsize=13, color=C["ink"])
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "fig03_research_process")


# ---------------------------------------------------------------- slide 4: one driver's choice
def fig_driver_choice():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.3})
    ax1.set_xlim(-1.6, 1.6); ax1.set_ylim(-1.75, 1.5); ax1.set_aspect("equal"); ax1.set_axis_off()
    ax1._skip_overlap_check = True
    for k in range(6):
        a = np.pi / 2 + k * np.pi / 3
        x, y = 1.05 * np.cos(a), 1.05 * np.sin(a)
        ax1.plot([0, x], [0, y], color=C["slate"], lw=1.4, zorder=1)
        ax1.scatter([x], [y], s=650, color=C["ev"] if k < 4 else C["ice"], zorder=2, edgecolors="white", lw=1.5)
    ax1.scatter([0], [0], s=1100, color="white", edgecolors=C["ink"], lw=2, zorder=3)
    ax1.text(0, 0, "You", ha="center", va="center", fontsize=14, color=C["ink"], zorder=4)
    ax1.text(0, -1.5, "4 of 6 contacts drive electric", ha="center", fontsize=14, color=C["ink"])
    ax1.set_title("One driver and their contacts", loc="left")

    I = np.linspace(0, 1, 200)
    ax2.plot(I, 1 / (1 + 2.5 * I), color=C["charge"], lw=2.5)
    ax2.fill_between(I, 1 / (1 + 2.5 * I), 1, color=C["ev"], alpha=0.12, lw=0)
    for I0, dy in [(0.3, 0.09), (0.4, 0.09), (1.0, 0.09)]:
        y = 1 / (1 + 2.5 * I0)
        ax2.scatter([I0], [y], s=60, color=C["charge"], zorder=3)
        ax2.text(I0, y + dy, f"{y:.0%}", ha="center", fontsize=14, color=C["ink"])
    ax2.text(0.62, 0.78, "EV pays off", fontsize=14, color="#006661")
    ax2.text(0.06, 0.12, "Petrol pays off", fontsize=14, color=C["slate"])
    ax2.set_xlim(-0.04, 1.04); ax2.set_ylim(-0.04, 1.02)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax2.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Charging availability (0 to 1)")
    ax2.set_ylabel("EV contacts needed")
    ax2.set_title("Critical mass falls as charging grows", loc="left")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.15)
    save(fig, "fig04_driver_choice")


# ---------------------------------------------------------------- slide 5: two speeds
def fig_two_speeds():
    K = Network(nx.complete_graph(N))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for X0, col, lab in [(0.60, C["ev"], "Start 60%"), (0.55, C["slate"], "Start 55%")]:
        X, I = simulate(K, X0, 0.30, rng_for(1, 99, 0))
        ax.plot(range(41), X[:41], color=col, lw=2.6)
        ax.plot(range(41), I[:41], color=col, lw=2, ls="--")
    ax.set_xlim(0, 40); ax.set_ylim(-0.02, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Round"); ax.set_ylabel("Share / level")
    ax.legend(handles=[Line2D([], [], color=C["ev"], lw=2.6, label="Start 60%"),
                       Line2D([], [], color=C["slate"], lw=2.6, label="Start 55%"),
                       Line2D([], [], color=C["ink"], lw=2.6, label="EV share"),
                       Line2D([], [], color=C["ink"], lw=2, ls="--", label="Charging availability")],
              loc="center right", ncol=1)
    fig.tight_layout()
    save(fig, "fig05_two_speeds")


# ---------------------------------------------------------------- slide 6: benchmark dot grids
def fig_benchmark_grids():
    K = Network(nx.complete_graph(N))
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for row, X0 in enumerate([0.55, 0.60]):
        S = states(K, X0, 0.30, rng_for(1, 99, 0), 2)
        for col in range(3):
            ax = axes[row, col]
            s = S[col].reshape(10, 20)
            yy, xx = np.mgrid[0:10, 0:20]
            ax.scatter(xx.ravel(), -yy.ravel(), s=46, c=[C["ev"] if v else C["ice"] for v in s.ravel()], lw=0)
            ax.set_axis_off(); ax._skip_overlap_check = True
            ax.set_xlim(-0.8, 19.8); ax.set_ylim(-9.8, 0.8)
            if row == 0:
                ax.set_title(f"Round {col}", fontsize=14)
            ax.text(9.5, -11.2, f"{S[col].mean():.0%} EV", ha="center", va="top", fontsize=14, color=C["ink"])
        axes[row, 0].text(-3.0, -4.5, f"Start {X0:.0%}", rotation=90, ha="center", va="center",
                          fontsize=15, fontweight="bold", color="#006661")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C["ev"], ms=10, label="EV driver"),
                        Line2D([], [], marker="o", ls="", color=C["ice"], ms=10, label="Petrol driver")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.12, hspace=0.45, wspace=0.08)
    save(fig, "fig06_benchmark_grids")


# ---------------------------------------------------------------- slide 7: tipping map
def fig_tipping_map():
    p1 = pd.read_csv(RESULTS / "part1_complete_graph.csv")
    M = p1.groupby(["I0", "X0"])["X_final"].mean().unstack("X0")
    step = 0.025
    fig, ax = plt.subplots(figsize=(8, 5.6))
    im = ax.imshow(M.values, origin="lower", cmap=SEQ, vmin=0, vmax=1, aspect="auto",
                   extent=[-step / 2, 1 + step / 2, -step / 2, 1 + step / 2], interpolation="nearest")
    I = np.linspace(0, 1, 200)
    ax.plot(1 / (1 + 2.5 * I), I, color=C["ink"], lw=1.6, ls="--")
    pts = [(0.55, 0.30, "o", "55%, charging 0.30: collapses"), (0.60, 0.30, "s", "60%, charging 0.30: tips"),
           (0.55, 0.40, "^", "55%, charging 0.40: tips")]
    for x, y, m, _ in pts:
        ax.scatter([x], [y], marker=m, s=110, facecolor="white", edgecolor=C["ink"], lw=1.8, zorder=3)
    ax.set_xlabel("Starting EV share"); ax.set_ylabel("Starting charging availability")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(False); ax._skip_overlap_check = True
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Final EV share"); cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(["0%", "50%", "100%"])
    cb.ax._skip_overlap_check = True
    handles = [Line2D([], [], color=C["ink"], lw=1.6, ls="--", label="Critical mass (exact formula)")] + \
              [Line2D([], [], marker=m, ls="", mfc="white", mec=C["ink"], ms=10, label=l) for _, _, m, l in pts]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 0.0), ncol=2, frameon=False, fontsize=12.5)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.14)
    save(fig, "fig07_tipping_map")


# ---------------------------------------------------------------- slide 9: network evidence
def fig_network_evidence():
    curves = pd.read_csv(RESULTS / "part2_success_curves.csv")
    curves["s"] = curves["X_final"] > 0.9
    cur = curves.groupby(["network", "X0"])["s"].agg(["sum", "count"]).reset_index()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.45})
    at = cur[np.isclose(cur.X0, 0.35)].set_index("network")
    for yv, net, lab, col in [(1, "ER", "Random contacts", C["er"]), (0, "BA", "With hubs", C["ba"])]:
        k, n = at.loc[net, "sum"], at.loc[net, "count"]
        lo, hi = wilson(k, n)
        ax1.barh(yv, k / n, color=col, height=0.55)
        ax1.plot([lo, hi], [yv, yv], color=C["ink"], lw=1.6)
        ax1.text(hi + 0.03, yv, f"{k / n:.0%}  ({k} of {n})", va="center", fontsize=14, color=C["ink"])
    ax1.set_yticks([1, 0]); ax1.set_yticklabels(["Random\ncontacts", "With hubs"])
    ax1.set_xlim(0, 1); ax1.set_xticks([0, 0.5, 1]); ax1.set_xticklabels(["0%", "50%", "100%"])
    ax1.set_xlabel("Runs that tipped"); ax1.grid(axis="y", visible=False)
    ax1.set_title("Start 35%, charging 0.30", loc="left")
    xs = np.linspace(0.2, 0.6, 400)
    ax2.plot(xs, (xs > 1 / 1.75).astype(float), color=C["slate"], lw=2.2)
    for net, col, m in [("ER", C["er"], "o"), ("BA", C["ba"], "s")]:
        d = cur[cur.network == net]
        p = d["sum"] / d["count"]; lo, hi = wilson(d["sum"].values, d["count"].values)
        ax2.errorbar(d.X0, p, yerr=[p - lo, hi - p], color=col, marker=m, ms=6, lw=2, capsize=2, elinewidth=1)
    ax2.axvline(0.35, color=C["slate"], lw=1, ls=":")
    ax2.set_xlim(0.2, 0.6); ax2.set_ylim(-0.02, 1.02)
    ax2.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6]); ax2.set_xticklabels(["20%", "30%", "40%", "50%", "60%"])
    ax2.set_yticks([0, 0.5, 1]); ax2.set_yticklabels(["0%", "50%", "100%"])
    ax2.set_xlabel("Starting EV share"); ax2.set_ylabel("Runs that tipped")
    ax2.set_title("Tipping curves", loc="left")
    fig.legend(handles=[Line2D([], [], color=C["er"], marker="o", lw=2, label="Random contacts"),
                        Line2D([], [], color=C["ba"], marker="s", lw=2, label="With hubs"),
                        Line2D([], [], color=C["slate"], lw=2.2, label="Everyone connected")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.6, -0.04), frameon=False)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.9, bottom=0.25)
    save(fig, "fig09_network_evidence")
    return at


# ---------------------------------------------------------------- slide 10: the trap
def trap_baseline(R=50):
    """The untreated runs of Part 3: BA networks 0 to 49, start 30% EV, charging 0.20 (as in notebook 5a)."""
    runs = [simulate(Network(make_graph("BA", r)), 0.30, 0.20, rng_for(3, r, 0)) for r in range(R)]
    return np.array([x for x, _ in runs]), np.array([i for _, i in runs])


def fig_trap():
    XB, IB = trap_baseline()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    t = np.arange(31)
    for Y, ls, lab in [(XB, "-", "EV share"), (IB, "--", "Charging availability")]:
        m = Y[:, :31].mean(0); h = 1.96 * Y[:, :31].std(0, ddof=1) / np.sqrt(len(Y))
        ax.fill_between(t, np.clip(m - h, 0, 1), np.clip(m + h, 0, 1), color=C["slate"], alpha=0.2, lw=0)
        ax.plot(t, m, color=C["slate"], lw=2.6 if ls == "-" else 2, ls=ls, label=lab)
    ax.set_xlim(0, 30); ax.set_ylim(-0.01, 0.4)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4]); ax.set_yticklabels(["0%", "10%", "20%", "30%", "40%"])
    ax.set_xlabel("Round"); ax.set_ylabel("Share / level")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fig10_trap")
    return XB


# ---------------------------------------------------------------- slides 11 and 12: policy timing and ceiling
def fig_policy(XB):
    p = pd.read_csv(RESULTS / "part3_policy_sweep.csv"); p["s"] = p.X_final > 0.9
    def cnt(pol, t, lvl):
        d = p[(p.policy == pol) & (p.t_start == t) & np.isclose(p.level, lvl)]
        return int(d.s.sum()), len(d)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    groups = ["Immediately", "One round later"]
    for gi, t in enumerate([0, 1]):
        for pi, (pol, lvl, col, lab) in enumerate([("Subsidy", 0.6, C["sub"], "Subsidy"),
                                                  ("Infrastructure shock", 0.25, C["shock"], "Charging expansion")]):
            k, n = cnt(pol, t, lvl)
            x = gi + (pi - 0.5) * 0.36
            ax.bar(x, k / n, width=0.32, color=col, label=lab if gi == 0 else None)
            ax.text(x, k / n + 0.03, f"{k} of {n}", ha="center", fontsize=14, color=C["ink"])
    ax.set_xticks([0, 1]); ax.set_xticklabels(groups)
    ax.set_ylim(0, 1.1); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0%", "50%", "100%"])
    ax.set_ylabel("Runs that tipped"); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fig11_timing")

    starts = sorted(p.t_start.unique())
    land = p.groupby(["policy", "t_start", "level"]).s.agg(["sum", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    alive = [(XB[:, t] > 0).mean() for t in starts]
    xpos = np.arange(len(starts))
    ax.plot(xpos, alive, color=C["slate"], lw=2, ls="--", label="Runs with an EV driver left")
    for pol, col, m, lab in [("Subsidy", C["sub"], "o", "Subsidy, best tested level"),
                             ("Infrastructure shock", C["shock"], "s", "Charging expansion, best tested level")]:
        best = land[land.policy == pol].sort_values("sum").groupby("t_start").tail(1).set_index("t_start").loc[starts]
        ph = best["sum"] / best["count"]; lo, hi = wilson(best["sum"].values, best["count"].values)
        ax.errorbar(xpos, ph, yerr=[ph - lo, hi - ph], color=col, marker=m, ms=7, lw=2.4, capsize=3, label=lab)
    ax.set_xticks(xpos); ax.set_xticklabels(starts)
    ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0%", "50%", "100%"])
    ax.set_xlabel("Round in which the policy starts"); ax.set_ylabel("Runs that tipped")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1, fontsize=13)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.96, bottom=0.42)
    save(fig, "fig12_ceiling")
    return land, alive


# ---------------------------------------------------------------- slide 13: the pilot
def fig_pilot():
    steps = [("Diagnose", "Uptake, charger access\nand utilisation now"),
             ("Choose", "Instrument that fits the\nbarrier residents report"),
             ("Review", "Extra uptake, charger use\nand cost before scaling")]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.set_xlim(0, 6.5); ax.set_ylim(0, 6); ax.set_axis_off(); ax._skip_overlap_check = True
    for i, (h, d) in enumerate(steps):
        y = 4.4 - i * 1.9
        ax.add_patch(FancyBboxPatch((0.2, y), 6.0, 1.3, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc="#E6F6F5" if i == 1 else "white", ec=C["charge"], lw=2))
        ax.text(0.5, y + 0.65, h, va="center", fontsize=16, fontweight="bold", color=C["charge"])
        ax.text(2.4, y + 0.65, d, va="center", fontsize=13.5, color=C["ink"])
        if i < 2:
            ax.annotate("", xy=(3.2, y - 0.55), xytext=(3.2, y - 0.05),
                        arrowprops=dict(arrowstyle="-|>", color=C["slate"], lw=1.6))
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "fig13_pilot")


def make_all(which=("all",)):
    """Draw the slide figures (all, or the named groups) in the POLDER style, without touching global settings."""
    OUT.mkdir(parents=True, exist_ok=True)
    run = lambda k: "all" in which or k in which
    with plt.style.context(STYLE, after_reset=True), plt.rc_context(RC):   # same look in the notebook and standalone
        if run("net"): print("network pair (network, tipping start, freezing start):", fig_network_pair())
        if run("loop"): fig_loop()
        if run("process"): fig_process()
        if run("choice"): fig_driver_choice()
        if run("speeds"): fig_two_speeds()
        if run("grids"): fig_benchmark_grids()
        if run("map"): fig_tipping_map()
        if run("evidence"): fig_network_evidence()
        if run("policy"):
            XB = fig_trap()
            fig_policy(XB)
        if run("pilot"): fig_pilot()


if __name__ == "__main__":
    make_all(tuple(sys.argv[1:]) or ("all",))
