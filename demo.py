"""Live demo: EV adoption as a coordination game on a contact network.

    python demo.py

Left: 200 drivers, teal for EV and grey for petrol. On a contact network a
larger dot means more contacts; "everyone connected" is drawn as a dot grid.
Right: EV share, charging availability and the share of EV contacts a driver
needs for an EV to pay off, over the rounds. Below it, the current state.

Controls
- Starting EV share and starting charging (sliders): restart with these values.
- Network: everyone connected, random contacts or with hubs.
- Play/pause runs one round per frame; Step runs one round; Reset restarts
  with the same drivers; New start draws new initial EV drivers.
- Start subsidy: adds the subsidy size to the EV benefit for the next 10 rounds.
- Expand charging: adds the boost to charging availability once, now.
- Scenes 1 to 5 set up the situations shown in the presentation.

The model is ev_model.py, the same code as the notebook, so every run here
can be reproduced there with the same seeds.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.widgets import Button, RadioButtons, Slider

import ev_model as m

C = dict(ev="#00A39B", ice="#C9CED6", ink="#222222", slate="#5F6B7A", charge="#006661",
         sub="#E6A700", shock="#6A4C93", edge="#DADDE2")
NETWORKS = {"Everyone connected": "complete", "Random contacts": "ER", "With hubs": "BA"}
SUB_ROUNDS = 10        # length of the subsidy
FRAME_MS = 650         # one round per frame while playing
MAX_ROUNDS = m.T       # same horizon as the notebook
CALM_ROUNDS = 25       # pause after this many rounds without any change (and no policy running)

# Scenes for the presentation: (network, network index r, X0, I0, key of the initial draw)
SCENES = {
    "1 All, 55%": ("complete", 0, 0.55, 0.30, (1, 99, 0)),
    "2 All, 60%": ("complete", 0, 0.60, 0.30, (1, 99, 0)),
    "3 Tips": ("BA", 0, 0.35, 0.30, (9, 0, 0)),
    "4 Freezes": ("BA", 0, 0.35, 0.30, (9, 0, 11)),
    "5 Trap": ("BA", 3, 0.30, 0.20, (3, 3, 0)),
}


class Simulation:
    """The model state, advanced one round at a time with the same order of events as ev_model.simulate."""

    def __init__(self, net, X0, I0, draw_key, params=m.PARAMS):
        self.net, self.p = net, params
        self.s = m.initial_state(net, X0, m.rng_for(*draw_key))
        self.I, self.t = I0, 0
        self.subsidy = None          # (size, first round, end round)
        self.boosts = []             # (size, round)
        self.pending_boost = 0.0
        self.last_change = 0
        self.X_hist, self.I_hist, self.need_hist = [self.s.mean()], [I0], [1 / self.a(0)]

    def a(self, t):
        """EV benefit multiplier a(I), including the subsidy if it runs in round t."""
        sub = self.subsidy
        da = sub[0] if (sub is not None and sub[1] <= t < sub[2]) else 0.0
        return self.p["a0"] + da + self.p["beta_I"] * self.I

    def start_subsidy(self, size):
        self.subsidy = (size, self.t, self.t + SUB_ROUNDS)
        self.need_hist[-1] = 1 / self.a(self.t)

    def expand_charging(self, size):
        self.pending_boost += size

    def step(self):
        if self.pending_boost:                   # a boost pressed in round t acts before round t's choices
            self.I = min(1.0, self.I + self.pending_boost)
            self.boosts.append((self.pending_boost, self.t))
            self.pending_boost = 0.0
        s_new = m.imitate(self.s, m.payoffs(self.s, self.net, self.a(self.t), self.p["b"]), self.net)
        if not np.array_equal(s_new, self.s):
            self.last_change = self.t + 1
        self.s = s_new
        self.I = min(1.0, max(0.0, self.I + self.p["g_I"] * (self.s.mean() - self.I)))
        self.t += 1
        self.X_hist.append(self.s.mean())
        self.I_hist.append(self.I)
        self.need_hist.append(min(1.0, 1 / self.a(self.t)))

    def policy_running(self):
        return self.pending_boost > 0 or (self.subsidy is not None and self.t < self.subsidy[2])

    def settled(self):
        X = self.s.mean()
        if self.policy_running():
            return False
        return X in (0.0, 1.0) or self.t - self.last_change >= CALM_ROUNDS or self.t >= MAX_ROUNDS


class Demo:
    def __init__(self):
        self.kind, self.r, self.X0, self.I0, self.draw = SCENES["3 Tips"]
        self.layouts, self.nets = {}, {}
        self.playing = False
        self._build_figure()
        self.restart()
        self.timer = self.fig.canvas.new_timer(interval=FRAME_MS)
        self.timer.add_callback(self.tick)
        self.timer.start()

    # Layout ----------------------------------------------------------------

    def _build_figure(self):
        self.fig = plt.figure(figsize=(14, 8.6))
        self.fig.text(0.03, 0.965, "EV adoption on a contact network", fontsize=17, fontweight="bold",
                      color=C["charge"], va="center")
        self.ax_net = self.fig.add_axes([0.02, 0.27, 0.53, 0.66])
        self.ax_net.set_axis_off()
        self.ax_ts = self.fig.add_axes([0.62, 0.61, 0.35, 0.31])
        ax_info = self.fig.add_axes([0.62, 0.25, 0.35, 0.2])
        ax_info.axis("off")
        self.info = ax_info.text(0.0, 1.0, "", va="top", family="monospace", fontsize=11, color=C["ink"])

        ax = self.ax_ts
        (self.l_X,) = ax.plot([], [], color=C["ev"], lw=2.4, label="EV share")
        (self.l_I,) = ax.plot([], [], color=C["charge"], lw=2, ls="--", label="Charging availability")
        (self.l_need,) = ax.plot([], [], color=C["slate"], lw=1.6, ls=":", label="EV contacts needed")
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Round")
        ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=3, fontsize=9.5, frameon=False)
        self.policy_marks = []

        # Starting conditions and policies
        self.s_X0 = Slider(self.fig.add_axes([0.16, 0.175, 0.25, 0.025]), "Starting EV share",
                           0.0, 1.0, valinit=self.X0, valstep=0.01, color=C["ev"], initcolor="none")
        self.s_I0 = Slider(self.fig.add_axes([0.16, 0.13, 0.25, 0.025]), "Starting charging",
                           0.0, 1.0, valinit=self.I0, valstep=0.01, color=C["charge"], initcolor="none")
        self.s_sub = Slider(self.fig.add_axes([0.70, 0.175, 0.13, 0.025]), "Subsidy size",
                            0.1, 4.0, valinit=0.6, valstep=0.1, color=C["sub"], initcolor="none")
        self.s_boost = Slider(self.fig.add_axes([0.70, 0.13, 0.13, 0.025]), "Charging boost",
                              0.05, 1.0, valinit=0.25, valstep=0.05, color=C["shock"], initcolor="none")
        self.b_sub = Button(self.fig.add_axes([0.87, 0.165, 0.11, 0.042]), "Start subsidy")
        self.b_boost = Button(self.fig.add_axes([0.87, 0.12, 0.11, 0.042]), "Expand charging")

        # Network choice and run controls
        self.radio = RadioButtons(self.fig.add_axes([0.445, 0.105, 0.14, 0.11], frameon=False),
                                  list(NETWORKS), active=2)
        self.b_play = Button(self.fig.add_axes([0.16, 0.05, 0.07, 0.042]), "Play")
        self.b_step = Button(self.fig.add_axes([0.24, 0.05, 0.07, 0.042]), "Step")
        self.b_reset = Button(self.fig.add_axes([0.32, 0.05, 0.07, 0.042]), "Reset")
        self.b_new = Button(self.fig.add_axes([0.40, 0.05, 0.09, 0.042]), "New start")
        self.b_scene = []
        for i, name in enumerate(SCENES):
            b = Button(self.fig.add_axes([0.56 + i * 0.083, 0.05, 0.077, 0.042]), name)
            b.on_clicked(lambda _e, n=name: self.load_scene(n))
            self.b_scene.append(b)
        for w in [self.b_sub, self.b_boost, self.b_play, self.b_step, self.b_reset, self.b_new, *self.b_scene]:
            w.label.set_fontsize(10)
        for lab in self.radio.labels:
            lab.set_fontsize(10.5)

        self.s_X0.on_changed(self.on_start_values)
        self.s_I0.on_changed(self.on_start_values)
        self.radio.on_clicked(self.on_network)
        self.b_play.on_clicked(self.toggle_play)
        self.b_step.on_clicked(self.step_once)
        self.b_reset.on_clicked(lambda _e: self.restart())
        self.b_new.on_clicked(self.new_start)
        self.b_sub.on_clicked(self.on_subsidy)
        self.b_boost.on_clicked(self.on_boost)

    # Network and drawing ---------------------------------------------------

    def network(self):
        key = (self.kind, self.r)
        if key not in self.nets:
            self.nets[key] = m.Network(m.make_graph(self.kind, self.r))
        return self.nets[key]

    def positions(self, net):
        key = (self.kind, self.r)
        if key not in self.layouts:
            if self.kind == "complete":
                yy, xx = np.mgrid[0:10, 0:20]
                self.layouts[key] = np.c_[xx.ravel(), -yy.ravel()].astype(float)
            else:
                pos = nx.spring_layout(net.G, seed=4, iterations=300, k=0.12)
                self.layouts[key] = np.array([pos[v] for v in net.nodes])
        return self.layouts[key]

    def draw_network(self):
        ax = self.ax_net
        ax.clear()
        ax.set_axis_off()
        net = self.sim.net
        xy = self.positions(net)
        if self.kind == "complete":
            sizes = np.full(net.n, 70.0)
        else:
            segs = [(xy[i], xy[j]) for i, j in zip(*np.triu(net.A).nonzero())]
            ax.add_collection(LineCollection(segs, colors=C["edge"], linewidths=0.5, alpha=0.6, zorder=1))
            sizes = 10 + 3.5 * net.k
        self.dots = ax.scatter(xy[:, 0], xy[:, 1], s=sizes, c=self.colors(), edgecolors="white",
                               linewidths=0.4, zorder=2)
        pad = 0.06 * (xy.max(0) - xy.min(0))
        ax.set_xlim(xy[:, 0].min() - pad[0], xy[:, 0].max() + pad[0])
        ax.set_ylim(xy[:, 1].min() - pad[1], xy[:, 1].max() + pad[1])
        if self.kind == "complete":
            ax.set_aspect("equal")

    def colors(self):
        return [C["ev"] if x else C["ice"] for x in self.sim.s]

    def redraw(self):
        sim = self.sim
        self.dots.set_facecolors(self.colors())
        t = np.arange(len(sim.X_hist))
        self.l_X.set_data(t, sim.X_hist)
        self.l_I.set_data(t, sim.I_hist)
        self.l_need.set_data(t, sim.need_hist)
        for mark in self.policy_marks:
            mark.remove()
        self.policy_marks = []
        if sim.subsidy is not None:
            self.policy_marks.append(self.ax_ts.axvspan(sim.subsidy[1], sim.subsidy[2], color=C["sub"],
                                                        alpha=0.18, lw=0))
        for _, rnd in sim.boosts:
            self.policy_marks.append(self.ax_ts.axvline(rnd, color=C["shock"], lw=1.8))
        self.ax_ts.set_xlim(0, max(30, sim.t + 5))
        self.info.set_text(self.status_text())
        self.fig.canvas.draw_idle()

    def status_text(self):
        sim = self.sim
        X = sim.s.mean()
        names = {v: k for k, v in NETWORKS.items()}
        if sim.subsidy is None:
            sub = "off"
        else:
            size, first, end = sim.subsidy
            sub = f"+{size:.1f}, rounds {first} to {end - 1}" + ("" if sim.t < end else " (ended)")
        boost = ", ".join(f"+{b:.2f} at round {r}" for b, r in sim.boosts) or "none"
        if sim.pending_boost:
            boost += f" (+{sim.pending_boost:.2f} next round)"
        if X == 1.0:
            state = "tipped: every driver is electric"
        elif X == 0.0:
            state = "no EV drivers left"
        elif sim.settled():
            state = "stable: EV drivers frozen in clusters"
        else:
            state = "running" if self.playing else "paused"
        return "\n".join([
            f"Round              {sim.t}",
            f"EV share           {X:.0%}  ({int(sim.s.sum())} of {sim.net.n} drivers)",
            f"Charging           {sim.I:.2f}",
            f"EV contacts needed {sim.need_hist[-1]:.0%}",
            "",
            f"Network            {names[self.kind]}",
            f"Subsidy            {sub}",
            f"Charging boost     {boost}",
            f"Status             {state}",
        ])

    # Callbacks -------------------------------------------------------------

    def restart(self):
        self.playing = False
        self.b_play.label.set_text("Play")
        self.sim = Simulation(self.network(), self.X0, self.I0, self.draw)
        self.draw_network()
        self.redraw()

    def load_scene(self, name):
        self.kind, self.r, self.X0, self.I0, self.draw = SCENES[name]
        for s, v in ((self.s_X0, self.X0), (self.s_I0, self.I0)):   # move sliders without triggering a restart
            s.eventson = False
            s.set_val(v)
            s.eventson = True
        self.radio.eventson = False
        self.radio.set_active(list(NETWORKS.values()).index(self.kind))
        self.radio.eventson = True
        self.restart()

    def on_start_values(self, _value):
        self.X0, self.I0 = round(self.s_X0.val, 2), round(self.s_I0.val, 2)
        self.restart()

    def on_network(self, label):
        self.kind = NETWORKS[label]
        self.r = 0
        self.draw = (9, self.r, 0)
        self.restart()

    def new_start(self, _event=None):
        self.draw = (self.draw[0], self.r, self.draw[2] + 1)
        self.restart()

    def toggle_play(self, _event=None):
        if self.sim.settled() and not self.playing:
            return
        self.playing = not self.playing
        self.b_play.label.set_text("Pause" if self.playing else "Play")
        self.redraw()

    def step_once(self, _event=None):
        if self.sim.t < MAX_ROUNDS:
            self.sim.step()
            self.redraw()

    def on_subsidy(self, _event=None):
        self.sim.start_subsidy(round(self.s_sub.val, 1))
        self.redraw()

    def on_boost(self, _event=None):
        self.sim.expand_charging(round(self.s_boost.val, 2))
        self.redraw()

    def tick(self):
        if not self.playing:
            return
        self.sim.step()
        if self.sim.settled():
            self.playing = False
            self.b_play.label.set_text("Play")
        self.redraw()


if __name__ == "__main__":
    plt.style.use(Path(__file__).parent / "polder.mplstyle")
    demo = Demo()   # keep a reference so the widgets stay alive
    plt.show()
