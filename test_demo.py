"""Checks that the demo's round-by-round engine reproduces the notebook model exactly.

    pytest test_demo.py      (or: python test_demo.py)
"""
import numpy as np

import ev_model as m
from demo import SCENES, SUB_ROUNDS, Simulation

ROUNDS = 40


def run_demo(net, X0, I0, key, subsidy_at=None, sub=0.6, boost_at=None, boost=0.25):
    sim = Simulation(net, X0, I0, key)
    for t in range(ROUNDS):
        if subsidy_at == t:
            sim.start_subsidy(sub)
        if boost_at == t:
            sim.expand_charging(boost)
        sim.step()
    return np.array(sim.X_hist), np.array(sim.I_hist)


def test_matches_notebook_model():
    for kind, r, X0, I0, key in SCENES.values():
        net = m.Network(m.make_graph(kind, r))
        cases = [({}, {}),
                 ({"subsidy_at": 0}, {"subsidy": (0.6, 0, SUB_ROUNDS)}),
                 ({"subsidy_at": 1, "sub": 2.6}, {"subsidy": (2.6, 1, 1 + SUB_ROUNDS)}),
                 ({"boost_at": 0}, {"shock": (0.25, 0)}),
                 ({"boost_at": 2, "boost": 1.0}, {"shock": (1.0, 2)})]
        for demo_kw, model_kw in cases:
            Xd, Id = run_demo(net, X0, I0, key, **demo_kw)
            Xm, Im = m.simulate(net, X0, I0, m.rng_for(*key), T=ROUNDS, **model_kw)
            assert np.allclose(Xd, Xm) and np.allclose(Id, Im), (kind, key, demo_kw)


def test_scenes_show_what_the_presentation_says():
    def final(name, **kw):
        kind, r, X0, I0, key = SCENES[name]
        return run_demo(m.Network(m.make_graph(kind, r)), X0, I0, key, **kw)[0]
    assert final("1 All, 55%")[1] == 0.0 and final("2 All, 60%")[1] == 1.0
    assert final("3 Tips")[-1] == 1.0 and final("4 Freezes")[-1] < 0.2
    assert final("5 Trap")[-1] < 0.1                       # no policy: trapped
    assert final("5 Trap", subsidy_at=0)[-1] == 1.0        # subsidy 0.6 at once: tips
    assert final("5 Trap", subsidy_at=1)[-1] < 0.1         # the same one round later: fails
    assert final("5 Trap", subsidy_at=1, sub=4.0)[-1] == 1.0   # a much larger one still rescues this network


if __name__ == "__main__":
    test_matches_notebook_model()
    test_scenes_show_what_the_presentation_says()
    print("All demo checks passed")
