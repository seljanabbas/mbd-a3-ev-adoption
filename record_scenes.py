"""Record the demo scenes as backup videos for the presentation (needs ffmpeg).

    python record_scenes.py

Writes videos/<scene>.mp4: the demo window, one round about every 0.6 s,
using exactly the same model, seeds and button presses as the live demo.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

HERE = Path(__file__).parent
plt.style.use(HERE / "polder.mplstyle")
import demo  # noqa: E402  (after the style is set)

FPS = 10
HOLD_ROUND = 6       # frames per round (0.6 s)
HOLD_START = 15      # frames on the starting state
HOLD_END = 25        # frames on the final state

# name: (scene, caption, rounds, actions {round: ("subsidy" | "boost", size)})
SCENES = {
    "1_all_connected_55": ("1 All, 55%", "Everyone connected, start 55%, charging 0.30", 4, {}),
    "2_all_connected_60": ("2 All, 60%", "Everyone connected, start 60%, charging 0.30", 4, {}),
    "3_network_tips": ("3 Tips", "Network with hubs, start 35%, charging 0.30: a cluster spreads", 12, {}),
    "4_network_freezes": ("4 Freezes", "Same network, other starting drivers: EV drivers freeze in clusters", 8, {}),
    "5_trap_no_policy": ("5 Trap", "The trap: start 30%, charging 0.20, no policy", 10, {}),
    "6_trap_subsidy_now": ("5 Trap", "Subsidy of 0.6 for 10 rounds, starting immediately", 14, {0: ("subsidy", 0.6)}),
    "7_trap_subsidy_late": ("5 Trap", "The same subsidy, one round later", 14, {1: ("subsidy", 0.6)}),
    "8_trap_strong_late": ("5 Trap", "One round late, a subsidy of 4.0: rescues this network, not every network",
                           14, {1: ("subsidy", 4.0)}),
    "9_trap_charging_now": ("5 Trap", "Charging expansion of 0.25, immediately", 14, {0: ("boost", 0.25)}),
}


def record(name, scene, caption, rounds, actions, out):
    d = demo.Demo()
    d.timer.stop()
    d.load_scene(scene)
    d.fig.texts[0].set_text(caption)
    writer = FFMpegWriter(fps=FPS, bitrate=4000)
    with writer.saving(d.fig, out / f"{name}.mp4", dpi=110):
        for _ in range(HOLD_START):
            writer.grab_frame()
        for t in range(rounds):
            if t in actions:
                kind, size = actions[t]
                if kind == "subsidy":
                    d.s_sub.set_val(size)
                    d.on_subsidy()
                else:
                    d.s_boost.set_val(size)
                    d.on_boost()
                for _ in range(HOLD_ROUND):
                    writer.grab_frame()
            d.step_once()
            for _ in range(HOLD_ROUND):
                writer.grab_frame()
        for _ in range(HOLD_END):
            writer.grab_frame()
    plt.close(d.fig)
    print("saved", name)


if __name__ == "__main__":
    out = HERE / "videos"
    out.mkdir(exist_ok=True)
    for name, spec in SCENES.items():
        record(name, *spec, out)
