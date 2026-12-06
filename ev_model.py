"""EV adoption model: a Stag Hunt on a network with infrastructure feedback.

The single source of the model. The notebook, the slide figures, the live demo
and the backup videos all import it, so they run exactly the same code.

Rules (assignment brief):
- Payoffs are degree-normalised: a petrol (ICE) driver earns b; an EV driver
  earns x_i * a(I), with x_i the share of EV neighbours and a(I) = a0 + beta_I * I.
- Synchronous imitation: every agent copies the strategy of the best-paid agent
  among its neighbours and itself. Exact ties go to the first candidate in the
  course code's order: the neighbours in graph order, then the agent itself.
- Infrastructure: I(t+1) = I(t) + g_I * (X(t+1) - I(t)), clipped to [0, 1].
"""
import numpy as np
import networkx as nx

SEED = 42             # every random stream is derived from this one number
N = 200               # population size
T = 150               # time horizon
PARAMS = dict(a0=1.0, b=1.0, beta_I=2.5, g_I=0.1)   # baseline parameters from the brief


def rng_for(*keys):
    """Independent, reproducible random stream for one (experiment, run, purpose) combination."""
    return np.random.default_rng([SEED, *keys])


def make_graph(kind, r):
    """Network r of the ensembles: 'ER' (p = 0.03), 'BA' (m = 3) or 'complete'."""
    if kind == "complete":
        return nx.complete_graph(N)
    gseed = int(rng_for(2, r, 7).integers(2**31))
    if kind == "ER":
        return nx.erdos_renyi_graph(N, 0.03, seed=gseed)
    return nx.barabasi_albert_graph(N, 3, seed=gseed)


class Network:
    """The graph as arrays: adjacency matrix, degrees, and for each agent the list of agents it compares."""

    def __init__(self, G):
        self.G = G
        self.nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(self.nodes)}
        self.n = len(self.nodes)
        self.A = nx.to_numpy_array(G, nodelist=self.nodes, weight=None)    # A[i, j] = 1 if i and j are neighbours
        self.k = self.A.sum(axis=1)                                         # degree of each agent
        # Candidates: the neighbours in graph order, then the agent itself (same order as the course code)
        self.cand = [np.array([idx[u] for u in G.neighbors(v)] + [i]) for i, v in enumerate(self.nodes)]


def payoffs(s, net, a, b):
    """Degree-normalised payoffs: ICE earns b, EV earns x_i * a, with x_i the share of EV neighbours."""
    x = (net.A @ s) / np.maximum(net.k, 1)
    return np.where(s == 1, x * a, b)


def imitate(s, pay, net):
    """Each agent copies the strategy of its best-paid candidate; np.argmax picks the first one on ties."""
    return np.array([s[c[np.argmax(pay[c])]] for c in net.cand])


def initial_state(net, X0, rng):
    """Random initial adopters: exactly round(X0 * N) EV drivers, independent of degree."""
    s = np.zeros(net.n)
    s[rng.choice(net.n, size=int(round(X0 * net.n)), replace=False)] = 1
    return s


def simulate(net, X0, I0, rng, T=T, subsidy=None, shock=None, seed_nodes=None, track=None, params=PARAMS):
    """One run.

    subsidy = (da, t_start, t_end): a0 raised by da in rounds t_start <= t < t_end.
    shock = (dI, t): infrastructure raised by dI before the choices of round t.
    seed_nodes = (indices, t): these agents switch to EV at round t.
    track = boolean mask of agents whose EV share is also recorded (e.g. hubs).
    Returns X(t), I(t) (length T + 1) and, with track, the tracked share.
    """
    a0, b, beta, g = params["a0"], params["b"], params["beta_I"], params["g_I"]
    s = initial_state(net, X0, rng)
    I = I0
    X_t, I_t = np.empty(T + 1), np.empty(T + 1)
    H_t = np.empty(T + 1) if track is not None else None
    X_t[0], I_t[0] = s.mean(), I
    if track is not None:
        H_t[0] = s[track].mean()
    last_event = max([-1] + [p[1] for p in (shock, seed_nodes) if p is not None] + ([subsidy[2]] if subsidy else []))
    for t in range(T):
        if shock is not None and t == shock[1]:
            I = min(1.0, I + shock[0])
        if seed_nodes is not None and t == seed_nodes[1]:
            s = s.copy()
            s[seed_nodes[0]] = 1
        da = subsidy[0] if (subsidy is not None and subsidy[1] <= t < subsidy[2]) else 0.0
        s = imitate(s, payoffs(s, net, a0 + da + beta * I, b), net)
        X = s.mean()
        I = min(1.0, max(0.0, I + g * (X - I)))
        X_t[t + 1], I_t[t + 1] = X, I
        if track is not None:
            H_t[t + 1] = s[track].mean()
        if (X == 0.0 or X == 1.0) and t >= last_event:      # absorbing: nobody left to imitate
            for u in range(t + 2, T + 1):
                I = min(1.0, max(0.0, I + g * (X - I)))
                X_t[u], I_t[u] = X, I
                if track is not None:
                    H_t[u] = H_t[t + 1]
            break
    return (X_t, I_t) if track is None else (X_t, I_t, H_t)


def settling_time(X_t):
    """Last round in which adoption still changed."""
    ch = np.flatnonzero(np.abs(np.diff(X_t)) > 1e-12)
    return int(ch[-1] + 1) if len(ch) else 0
