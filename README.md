# EV adoption as a coordination problem

Model-Based Decision Making, Assignment 3, University of Amsterdam.

An agent-based model of electric vehicle (EV) adoption as a Stag Hunt with infrastructure feedback. Drivers choose EV or petrol (ICE), earn payoffs from their neighbours, and copy the best-paid agent among themselves and their neighbours. Charging infrastructure follows adoption with a lag. The notebook answers three questions:

| Part | Question | Figure |
|---|---|---|
| 1 | Where is the tipping boundary on a fully connected network? | `figures/fig1_tipping_landscape` |
| 2 | How do random (Erdős–Rényi) and scale-free (Barabási–Albert) networks change coordination? | `figures/fig2_topology` |
| 3 | Can a temporary subsidy or an infrastructure shock escape the low-adoption trap, and when? | `figures/fig3_policies` |

## Contents

| File / folder | What it is |
|---|---|
| `ev_adoption.ipynb` | Model, validation, experiments and figures, from top to bottom. |
| `course_code/` | The course's Mesa model and helpers. `ev_core_original.py` is the file as provided; `ev_core.py` is the same file with three fixes, marked `# FIX`, that make it follow the assignment brief (see below). `README_course.md` is the course README. |
| `figures/` | Report figures as vector PDF and PNG. |
| `results/` | Cached simulation results (one row per run) and summary tables. `report_numbers.json` holds every number quoted in the report. |
| `requirements.txt` | Python packages with the versions used. |

## How to reproduce

```bash
pip install -r requirements.txt
jupyter notebook ev_adoption.ipynb   # then Restart & Run All
```

- When a file in `results/` exists, the notebook loads it instead of rerunning the sweep. Set `FORCE_RERUN = True` in cell 1b to recompute everything (about 2 minutes on a laptop).
- All randomness comes from one global `SEED = 42` through `numpy.random.default_rng([SEED, ...])`. Each experiment, run and purpose has its own stream, so results are identical on every rerun, and policy scenarios share the same networks and initial adopters (common random numbers).
- Every figure passes an automatic check for overlapping text and a minimum font size of 7 pt before it is saved.

## Validation against the course code

The provided `ev_core.py` differs from the assignment brief in three ways:

1. Payoffs are **summed** over neighbours instead of averaged per neighbour (brief, Eq. 2).
2. Strategy updates are **not synchronous**: `advance()` overwrites each agent's strategy immediately, so agents later in the loop copy neighbours' already-updated strategies (brief, Eq. 6).
3. `advance()` defaults to `"imitate"`, so the `logit` option is silently ignored (not used here).

`course_code/ev_core.py` fixes these three points and nothing else. Notebook section 2c shows that our vectorised model gives **identical** X(t) and I(t) to the fixed Mesa model in all 129 test runs (ER, BA and complete graph; no policy, subsidy and infrastructure shock), and that the unfixed file would lower the Part 2 transition probability from 0.29 to 0.14 (ER) and from 0.52 to 0.11 (BA). Part 1 is unaffected, because on the complete graph all agents have the same degree.

## Model in brief

- **Payoffs:** an ICE driver earns b = 1; an EV driver earns xᵢ · a(I), where xᵢ is the share of EV neighbours and a(I) = a₀ + β_I · I (a₀ = 1, β_I = 2.5).
- **Update:** synchronous imitation of the best-paid agent among oneself and one's neighbours; exact ties go to the first candidate in the course code's order (neighbours in graph order, then the agent itself).
- **Infrastructure:** I(t+1) = I(t) + g_I (X(t+1) − I(t)), clipped to [0, 1], with g_I = 0.1.
- **Networks:** N = 200; complete graph, Erdős–Rényi (p = 0.03) and Barabási–Albert (m = 3), mean degree about 6. A new network and seeding per replicate.
- **Policies:** a subsidy Δa₀ for 10 steps, or a one-time infrastructure increase ΔI, swept over intensity and start time.
