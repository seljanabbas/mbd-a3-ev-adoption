# EV adoption as a coordination problem

Model-Based Decision Making, Assignment 3, University of Amsterdam.

An agent-based model of electric vehicle (EV) adoption as a Stag Hunt with infrastructure feedback. Drivers choose EV or petrol (ICE), earn payoffs from their contacts, and copy the best-paid driver among their contacts and themselves. Charging infrastructure follows adoption with a lag. The project has three parts:

| Part | Question | Report figure |
|---|---|---|
| 1 | Where is the tipping boundary when everyone is connected? | `figures/fig1_tipping_landscape` |
| 2 | How do random (Erdős–Rényi) and scale-free (Barabási–Albert) networks change coordination? | `figures/fig2_topology` |
| 3 | Can a temporary subsidy or a charging expansion escape the low-adoption trap, and when? | `figures/fig3_policies` |

The same model also drives a presentation for the Municipality of Amsterdam: 13 slide figures and a live demo.

## Contents

| File / folder | What it is |
|---|---|
| `Assignment3_EV_adoption.ipynb` | Validation, experiments, report figures and slide figures, from top to bottom |
| `ev_model.py` | The model: payoffs, imitation, infrastructure, one simulation run. Imported by everything else |
| `plot_utils.py` | The figure check (overlapping text, minimum font size) used for every figure |
| `slide_figures.py` | The 13 presentation figures, from the cached results |
| `demo.py` | Live demo: the model running round by round on a network, with policy buttons |
| `test_demo.py` | Checks that the demo reproduces `ev_model.simulate` exactly and that each scene shows what the presentation says |
| `record_scenes.py` | Records the demo scenes as backup videos |
| `polder.mplstyle` | POLDER figure style, used for the slide figures and the demo |
| `course_code/` | The course's Mesa model: `ev_core_original.py` as provided, `ev_core.py` with three fixes marked `# FIX` (see below), and the course's helpers and README |
| `figures/` | Report figures (PDF and PNG); `figures/slides/` holds the slide figures (PNG and SVG) |
| `results/` | Cached simulation results (one row per run), summary tables, and `report_numbers.json` with every number quoted in the report |
| `videos/` | Backup videos of the demo scenes (MP4) |
| `requirements.txt` | Python packages with the versions used |

## How to reproduce

```bash
pip install -r requirements.txt
jupyter notebook Assignment3_EV_adoption.ipynb   # then Restart & Run All
python demo.py                                   # live demo (opens a window)
python test_demo.py                              # demo checks (about 20 s)
python record_scenes.py                          # backup videos (about 1 minute, needs ffmpeg)
```

- When a file in `results/` exists, the notebook loads it instead of rerunning the sweep. Set `FORCE_RERUN = True` in cell 1b to recompute everything (about 20 minutes on a laptop, most of it the Part 3 policy sweep).
- All randomness comes from one global `SEED = 42` through `numpy.random.default_rng([SEED, ...])`. Each experiment, run and purpose has its own stream, so results are identical on every rerun, and policy scenarios share the same networks and initial adopters (common random numbers).
- Every figure passes an automatic check for overlapping text and a minimum font size (7 pt for report figures, 12 pt for slide figures) before it is saved.

## Model in brief

- **Payoffs:** a petrol driver earns b = 1; an EV driver earns xᵢ · a(I), where xᵢ is the share of EV contacts and a(I) = a₀ + β_I · I (a₀ = 1, β_I = 2.5).
- **Update:** synchronous imitation of the best-paid driver among one's contacts and oneself; exact ties go to the first candidate in the course code's order (contacts in graph order, then oneself).
- **Infrastructure:** I(t+1) = I(t) + g_I · (X(t+1) − I(t)), clipped to [0, 1], with g_I = 0.1.
- **Networks:** N = 200; everyone connected, Erdős–Rényi (p = 0.03) and Barabási–Albert (m = 3), mean degree about 6. A new network and new initial adopters per replicate.
- **Policies:** a subsidy Δa₀ for 10 rounds, or a one-off charging expansion ΔI, swept over intensity and start round.

## Validation against the course code

When writing the code, it was based on **the initial version of the assignment code** `ev_core.py`, before the course repo was updated by Mike. The initial version of the assignment code differed from the brief in three ways:

1. Payoffs are **summed** over neighbours instead of averaged per neighbour (brief, Eq. 2).
2. Strategy updates are **not synchronous**: `advance()` overwrites each agent's strategy immediately, so agents later in the loop copy neighbours' already-updated strategies (brief, Eq. 6).
3. `advance()` defaults to `"imitate"`, so the `logit` option is silently ignored (not used here).

`course_code/ev_core.py` fixes these three points and nothing else. Notebook section 2c shows that our model gives **identical** X(t) and I(t) to the fixed Mesa model in all 129 test runs (ER, BA and everyone connected; no policy, subsidy and charging expansion), and how much the unfixed file would change Part 2. Part 1 is unaffected, because when everyone is connected all agents have the same degree.

## Presentation material

**Slide figures** (`figures/slides/`, drawn by `slide_figures.py` or notebook section 7):

| Slide | Figure | Shows |
|---|---|---|
| 1 | `fig01_title_network` | A contact network of 200 drivers mid-cascade |
| 2 | `fig02_feedback_loop` | The feedback loop between EV drivers and public charging |
| 3 | `fig03_research_process` | The research steps and the slides that cover them |
| 4 | `fig04_driver_choice` | One driver's contacts, and the critical mass against charging |
| 5 | `fig05_two_speeds` | Adoption is decided in one round; charging follows over 20 to 30 |
| 6 | `fig06_benchmark_grids` | Everyone connected: 55% collapses, 60% takes over |
| 7 | `fig07_tipping_map` | The tipping map with the exact formula |
| 8 | `fig08_network_snapshots` | One network, two starts: a cascade and frozen clusters |
| 9 | `fig09_network_evidence` | How often runs tip, by network |
| 10 | `fig10_trap` | The low-adoption trap without policy |
| 11 | `fig11_timing` | The same policies immediately vs one round later |
| 12 | `fig12_ceiling` | The best result any tested intensity reaches, by start round |
| 13 | `fig13_pilot` | The three steps of the proposed pilot |

**Live demo** (`python demo.py`). Left: 200 drivers, teal for EV and grey for petrol, recoloured every round. Right: EV share, charging availability and the share of EV contacts needed, over the rounds, with the current state below. Controls: starting EV share and charging, network type, play, step, reset, new start, and two policy buttons (subsidy for 10 rounds, charging expansion once) with a size slider each. Scene buttons 1 to 5 set up the situations shown in the presentation:

1. Everyone connected, start 55%: press Step, everything collapses.
2. Everyone connected, start 60%: press Step, everyone switches.
3. Network with hubs, start 35%: press Play, a cluster spreads.
4. The same network with other starting drivers: EV drivers freeze in clusters.
5. The trap (30% EV, charging 0.20): a subsidy of 0.6 started immediately tips it; the same subsidy one round later does not; a subsidy of 4.0 one round later still rescues this network, because a few EV drivers survived. In 10 of the 50 test networks none survive, and then no policy helps.

**Backup videos** (`videos/`, made by `record_scenes.py`): the same scenes with the same model, seeds and button presses, for a hidden slide in case the live window fails.

## References

- Helmus, J. R., Lees, M. H., & van den Hoed, R. (2020). A data driven typology of electric vehicle user types and charging sessions. *Transportation Research Part C, 115*, 102637.
- Kazil, J., Masad, D., & Crooks, A. (2020). Utilizing Python for agent-based modeling: The Mesa framework. In *Social, Cultural, and Behavioral Modeling* (pp. 308–317). Springer.
- Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008). Exploring network structure, dynamics, and function using NetworkX. In *Proceedings of the 7th Python in Science Conference* (pp. 11–15).
