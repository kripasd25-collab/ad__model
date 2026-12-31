"""
Diseased-AD autophagy-lysosome model (Sasidharakurup et al., Fig. 2b) coupled to a spiking neuron.

Molecular layer : Antimony/SBML model simulated with Tellurium (libRoadRunner).
Neuron layer    : Izhikevich regular-spiking neuron whose input and recovery
                  parameters are driven by the molecular time series.
If Tellurium is not installed, an equivalent SciPy solver is used (same reaction table).
"""
import numpy as np

try:
    import tellurium as te
    HAVE_TELLURIUM = True
except Exception:  # pragma: no cover
    te = None
    HAVE_TELLURIUM = False

# ---------------------------------------------------------------- model definition
SPECIES = {  # name: (initial value, label, plotted in paper Fig 2b?)
    "Lip":   (0.0, "Lipofuscin aggregate", True),
    "Ab":    (0.0, "Amyloid beta (Aβ)", True),
    "Ub":    (0.0, "Ubiquitinated cargo", True),
    "APP":   (0.3, "APP", True),
    "Leak":  (0.0, "Lysosome leakage", True),
    "OH":    (0.0, "OH free radical", True),
    "Lyso":  (10.0, "Intact lysosome pool*", False),
    "ProC3": (1.0, "Pro-caspase-3*", False),
    "C3":    (0.0, "Active caspase-3*", False),
}
# * not plotted in Fig 2b; added so the dynamics (leakage peak, caspase link in text) are mechanistic.

PARAMS = {  # least-squares fit to values read off Fig 2b (diseased AD panel)
    "kOHs": 0.188, "kOHd": 0.6262, "kLip": 0.4841, "kLeak": 0.1091, "KmL": 2.3269,
    "kClr": 0.0624, "kAPPs": 0.6865, "kAPPd": 1.7397, "kAb": 0.4957, "aL": 0.3459,
    "kAbd": 1.5516, "KmA": 49.975, "kUb": 0.0077, "kUbd": 2.9298, "KmU": 41.4159,
    "kC3": 0.0084,
}

REACTIONS = [  # id, reactants, products, rate law
    ("J_OHs",  [],        ["OH"],    "kOHs"),
    ("J_OHd",  ["OH"],    [],        "kOHd*OH"),
    ("J_Lip",  [],        ["Lip"],   "kLip*OH"),
    ("J_Leak", ["Lyso"],  ["Leak"],  "kLeak*Lip*Lyso/(KmL+Lyso)"),
    ("J_Clr",  ["Leak"],  [],        "kClr*Leak"),
    ("J_APPs", [],        ["APP"],   "kAPPs"),
    ("J_APPd", ["APP"],   [],        "kAPPd*APP"),
    ("J_Ab",   ["APP"],   ["Ab"],    "kAb*APP*(1+aL*Leak)"),
    ("J_Abd",  ["Ab"],    [],        "kAbd*Ab*Lyso/(KmA+Lyso)"),
    ("J_Ub",   [],        ["Ub"],    "kUb*Ab"),
    ("J_Ubd",  ["Ub"],    [],        "kUbd*Ub*Lyso/(KmU+Lyso)"),
    ("J_C3",   ["ProC3"], ["C3"],    "kC3*Leak*ProC3"),
]
NAMES = list(SPECIES)


def antimony_source():
    lines = ["model ad_lysosome_diseased()"]
    for r, re, pr, law in REACTIONS:
        lines.append(f"  {r}: {' + '.join(re)} -> {' + '.join(pr)}; {law};")
    for s, (v, _, _) in SPECIES.items():
        lines.append(f"  {s} = {v};")
    for k, v in PARAMS.items():
        lines.append(f"  {k} = {v};")
    lines.append("end")
    return "\n".join(lines)


# ---------------------------------------------------------------- molecular simulation
_rr = None


def simulate_molecular(t_end=95, overrides=None, init=None):
    """Return (t, {species: array}). overrides: parameter values; init: initial values."""
    p = dict(PARAMS, **(overrides or {}))
    x0 = {s: v[0] for s, v in SPECIES.items()}
    x0.update(init or {})
    n = int(t_end) + 1
    if HAVE_TELLURIUM:
        global _rr
        if _rr is None:
            _rr = te.loada(antimony_source())
        r = _rr
        r.resetAll()
        for k, v in p.items():
            r[k] = float(v)
        for s, v in x0.items():
            r[s] = float(v)
        r.timeCourseSelections = ["time"] + NAMES
        out = r.simulate(0, t_end, n)
        return np.array(out[:, 0]), {s: np.array(out[:, i + 1]) for i, s in enumerate(NAMES)}
    # --- SciPy fallback built from the same reaction table
    from scipy.integrate import solve_ivp
    laws = [compile(l, "<rate>", "eval") for *_, l in REACTIONS]
    idx = {s: i for i, s in enumerate(NAMES)}

    def f(t, x):
        env = dict(p, **{s: x[i] for s, i in idx.items()})
        dx = np.zeros(len(NAMES))
        for (_, re, pr, _), c in zip(REACTIONS, laws):
            v = eval(c, {}, env)
            for s in re: dx[idx[s]] -= v
            for s in pr: dx[idx[s]] += v
        return dx
    t = np.linspace(0, t_end, n)
    sol = solve_ivp(f, (0, t_end), [x0[s] for s in NAMES], t_eval=t, method="LSODA", rtol=1e-8, atol=1e-10)
    return sol.t, {s: sol.y[i] for s, i in idx.items()}


# ---------------------------------------------------------------- neuron coupling
def coupling_state(mol, k, cfg):
    """Map molecular state at index k to neuron parameters (modelling assumptions, adjustable)."""
    ab = mol["Ab"][k] / cfg["ab_ref"]
    ox = (mol["Leak"][k] / cfg["leak_ref"]) + (mol["OH"][k] / cfg["oh_ref"]) * 0.0
    c3 = mol["C3"][k] / (mol["C3"][k] + mol["ProC3"][k] + 1e-12)   # fraction of caspase-3 active
    health = 0.0 if c3 >= cfg["death_thr"] else max(0.0, 1.0 - c3 / cfg["death_thr"])
    I = cfg["I0"] * health + cfg["g_ab"] * ab * (health > 0)   # Aβ drive persists until the cell dies
    d = cfg["d0"] * (1 + cfg["g_leak"] * ox)       # leakage/ROS -> stronger post-spike adaptation
    return I, d, health, c3


def run_neuron(mol, cfg, n_win=48, win_ms=1000.0, dt=0.5, seed=1, keep_trace_at=None):
    """Slide through molecular time; simulate one Izhikevich neuron per window."""
    rng = np.random.default_rng(seed)
    t_idx = np.linspace(0, len(mol["Ab"]) - 1, n_win).round().astype(int)
    a, b, c = 0.02, 0.2, -65.0
    rates, spikes, healths, Is, c3s, trace = [], [], [], [], [], None
    steps = int(win_ms / dt)
    v, u = -65.0, 0.2 * -65.0
    for w, k in enumerate(t_idx):
        I, d, health, c3 = coupling_state(mol, k, cfg)
        sp, vt = [], np.empty(steps)
        for i in range(steps):
            noise = cfg["noise"] * rng.standard_normal() * (health > 0)
            if health == 0:
                v, u = -65.0, 0.2 * -65.0
            else:
                v += dt * (0.04 * v * v + 5 * v + 140 - u + I + noise)
                u += dt * a * (b * v - u)
                if v >= 30:
                    sp.append(i * dt); v = c; u += d
                    vt[i] = 30; continue
            vt[i] = v
        spikes.append(np.array(sp)); rates.append(len(sp) * 1000.0 / win_ms)
        healths.append(health); Is.append(I); c3s.append(c3)
        if keep_trace_at is not None and w == keep_trace_at:
            trace = (np.arange(steps) * dt, vt)
    return dict(t_idx=t_idx, rates=np.array(rates), spikes=spikes, health=np.array(healths),
                I=np.array(Is), c3=np.array(c3s), trace=trace)


DEFAULT_NEURON = dict(I0=10.0, g_ab=6.0, ab_ref=15.0, leak_ref=4.0, oh_ref=0.3, g_leak=0.3,
                      d0=8.0, death_thr=0.7, noise=1.0)
def simulate_single_neuron_window(mol_snapshot, cfg, win_ms=1000.0, dt=0.5, seed=1):
    """Simulate a single 1s neuron window using a clamped dictionary of molecular values."""
    mol_arr = {s: np.array([val]) for s, val in mol_snapshot.items()}
    I, d, health, c3 = coupling_state(mol_arr, 0, cfg)

    rng = np.random.default_rng(seed)
    a, b, c = 0.02, 0.2, -65.0
    steps = int(win_ms / dt)
    v, u = -65.0, 0.2 * -65.0
    sp, vt = [], np.empty(steps)

    for i in range(steps):
        noise = cfg["noise"] * rng.standard_normal() * (health > 0)
        if health == 0:
            v, u = -65.0, 0.2 * -65.0
        else:
            v += dt * (0.04 * v * v + 5 * v + 140 - u + I + noise)
            u += dt * a * (b * v - u)
            if v >= 30:
                sp.append(i * dt)
                v = c
                u += d
                vt[i] = 30
                continue
        vt[i] = v

    rate = len(sp) * 1000.0 / win_ms
    return dict(
        rate=rate,
        spikes=np.array(sp),
        health=health,
        I=I,
        d=d,
        c3=c3,
        trace=(np.arange(steps) * dt, vt),
    )

