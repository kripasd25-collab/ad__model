import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import ad_model as m

st.set_page_config(page_title="AD lysosome → neuron", layout="wide")
st.title("Diseased Alzheimer's model: molecular concentrations + neuron spiking")

# ------------------------------------------------------------------ sidebar
sb = st.sidebar
sb.header("Molecular model")
T = sb.slider("Simulated time (a.u.)", 50, 200, 95, 5)
oh = sb.slider("Free-radical production (kOHs ×)", 0.0, 3.0, 1.0, 0.1)
lip = sb.slider("Lipofuscin formation (kLip ×)", 0.0, 3.0, 1.0, 0.1)
ab = sb.slider("Aβ generation (kAb ×)", 0.0, 3.0, 1.0, 0.1)
lyso = sb.slider("Initial intact lysosome pool", 2.0, 30.0, 10.0, 1.0,
                 help="Larger pool = more lysosomal reserve (proxy for enhanced clearance).")
with sb.expander("Advanced rate constants"):
    adv = {k: sb.number_input(k, value=float(v), format="%.4f") for k, v in m.PARAMS.items()}

sb.header("Neuron coupling")
cfg = dict(m.DEFAULT_NEURON)
cfg["I0"] = sb.slider("Baseline drive I0", 4.0, 20.0, cfg["I0"], 0.5)
cfg["g_ab"] = sb.slider("Aβ → excitatory drive gain", 0.0, 40.0, cfg["g_ab"], 1.0)
cfg["g_leak"] = sb.slider("Leakage → adaptation gain", 0.0, 2.0, cfg["g_leak"], 0.1)
cfg["death_thr"] = sb.slider("Caspase-3 death threshold (active fraction)", 0.3, 1.0, cfg["death_thr"], 0.05)
cfg["noise"] = sb.slider("Synaptic noise", 0.0, 4.0, cfg["noise"], 0.25)
n_win = sb.slider("Neuron windows (1 s each)", 24, 96, 48, 4)

# ------------------------------------------------------------------ simulate
over = dict(adv)
over["kOHs"] *= oh; over["kLip"] *= lip; over["kAb"] *= ab


@st.cache_data(show_spinner="Simulating…")
def simulate(T, over_items, lyso, cfg_items, n_win):
    t, mol = m.simulate_molecular(T, dict(over_items), {"Lyso": lyso})
    return t, mol, cfg_items


t, mol, _ = simulate(T, tuple(over.items()), lyso, tuple(cfg.items()), n_win)
# ------------------------------------------------------------------ pause & transfer control
st.divider()
ctrl_col1, ctrl_col2 = st.columns([2, 1])
with ctrl_col1:
    win = st.slider("Inspect / Pause at molecular time (a.u.)", 0.0, float(T), float(T) * 0.25, float(T) / (n_win - 1))
with ctrl_col2:
    st.write("")  # Vertical alignment spacer
    paused = st.toggle("⏸️ Pause & Transfer at this time", value=False,
                       help="Freezes molecular concentrations at the selected time and lets you edit them before sending to the neuron.")

k_win = int(round(win / T * (n_win - 1)))
nr = m.run_neuron(mol, cfg, n_win=n_win, keep_trace_at=k_win)
t_win = t[nr["t_idx"]]
idx_mol = nr["t_idx"][k_win]  # Exact index in the molecular time array

# Default snapshot taken from the simulation at the paused time
clamped_mol = {s: float(mol[s][idx_mol]) for s in m.NAMES}

if paused:
    with st.container(border=True):
        st.markdown(f"### ⏸️ Paused at Molecular Time `t = {t[idx_mol]:.1f}`")
        st.caption("Edit any molecular concentration below to test 'what-if' interventions, then inspect the transferred effect on the neuron.")
        
        edit_cols = st.columns(3)
        for i, s in enumerate(m.NAMES):
            with edit_cols[i % 3]:
                clamped_mol[s] = st.number_input(
                    f"{m.SPECIES[s][1]} ({s})",
                    min_value=0.0,
                    value=float(mol[s][idx_mol]),
                    step=0.1,
                    format="%.3f",
                    key=f"clamp_{s}"
                )

# Run the single-window neuron simulation with either the natural or edited values
transferred_nr = m.simulate_single_neuron_window(clamped_mol, cfg)

# ------------------------------------------------------------------ plots
c1, c2 = st.columns(2)
with c1:
    st.subheader("Molecular concentrations")
    shown = st.multiselect("Species", m.NAMES, default=[s for s in m.NAMES if m.SPECIES[s][2]],
                           format_func=lambda s: m.SPECIES[s][1])
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for s in shown:
        ax.plot(t, mol[s], label=m.SPECIES[s][1], ls="-" if m.SPECIES[s][2] else "--")
    ax.axvline(t[idx_mol], color="red" if paused else "k", lw=1.2 if paused else 0.8, ls="--" if paused else ":")
    ax.set_xlabel("Time (a.u.)"); ax.set_ylabel("Relative concentration")
    ax.legend(fontsize=7, loc="upper left"); st.pyplot(fig)

with c2:
    st.subheader("Neuron firing vs. molecular state")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(t_win, nr["rates"], "o-", color="tab:red", alpha=0.4 if paused else 1.0, label="Baseline firing rate (Hz)")
    if paused:
        ax.scatter([t[idx_mol]], [transferred_nr["rate"]], color="darkred", s=90, zorder=5, label="Transferred rate (Hz)")
    ax.set_xlabel("Molecular time (a.u.)"); ax.set_ylabel("Firing rate (Hz)", color="tab:red")
    ax2 = ax.twinx()
    ax2.plot(t, mol["Ab"], color="tab:blue", alpha=.6, label="Aβ")
    ax2.plot(t, 5 * mol["C3"], color="tab:purple", alpha=.6, label="Active caspase-3 ×5")
    ax2.set_ylabel("Aβ / caspase-3 (scaled)")
    ax.axvline(t[idx_mol], color="red" if paused else "k", lw=1.2 if paused else 0.8, ls="--" if paused else ":")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right"); st.pyplot(fig)

c3, c4 = st.columns(2)
with c3:
    st.subheader("Spike raster (all windows)")
    fig, ax = plt.subplots(figsize=(6, 3))
    for i, sp in enumerate(nr["spikes"]):
        ax.plot(sp / 1000.0, np.full(len(sp), i), "|", color="k", ms=3)
    ax.axhline(k_win, color="red" if paused else "gray", lw=0.8, ls="--")
    ax.set_xlabel("Time within window (s)"); ax.set_ylabel("Window # (molecular time →)")
    st.pyplot(fig)

with c4:
    status_tag = " [CLAMPED TRANSFER]" if paused else ""
    st.subheader(f"Membrane potential at t ≈ {t[idx_mol]:.1f}{status_tag}")
    fig, ax = plt.subplots(figsize=(6, 3))
    tt, vv = transferred_nr["trace"]
    ax.plot(tt, vv, lw=0.7, color="tab:orange" if paused else "tab:green")
    ax.set_xlabel("ms"); ax.set_ylabel("V (mV)")
    st.pyplot(fig)
    st.caption(f"Drive I = {transferred_nr['I']:.1f} · Adaptation d = {transferred_nr['d']:.1f} · "
               f"Health = {transferred_nr['health']:.2f} · Active C3 = {transferred_nr['c3']:.2f} · "
               f"Rate = {transferred_nr['rate']:.0f} Hz")

# ------------------------------------------------------------------ state readout ("what happens at that time")
with st.container(border=True):
    st.subheader(f"📋 What is happening at t = {t[idx_mol]:.1f}")
    
    # Determine biological & electrophysiological stage
    c3_frac = transferred_nr["c3"]
    health = transferred_nr["health"]
    rate = transferred_nr["rate"]
    
    if health == 0.0:
        stage = "💀 **Apoptotic Cell Death (Silenced):** Active caspase-3 has crossed the death threshold. The neuron can no longer maintain membrane potential and firing has stopped (0 Hz)."
    elif rate > cfg["I0"] * 1.6:
        stage = "⚡ **Aβ-Driven Hyperexcitability:** High Amyloid-β is boosting excitatory drive (`I`), pushing the neuron to fire faster than its healthy baseline despite early lysosomal stress."
    elif health < 0.6:
        stage = "⚠️ **Neurodegenerative Decline:** Lysosomal leakage has activated caspase-3, reducing neuronal health and dampening firing rate. High post-spike adaptation (`d`) is slowing recovery between spikes."
    else:
        stage = "🟢 **Compensated / Early Stage:** Intact lysosomes are still clearing cargo effectively. Caspase-3 remains low and the neuron fires near its normal baseline."

    st.markdown(stage)

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Intact Lysosomes", f"{clamped_mol['Lyso']:.2f}", f"{clamped_mol['Lyso'] - 10.0:+.2f} vs init")
    m_col2.metric("Amyloid-β (Aβ)", f"{clamped_mol['Ab']:.2f}")
    m_col3.metric("Lysosome Leakage", f"{clamped_mol['Leak']:.2f}")
    m_col4.metric("Firing Rate", f"{rate:.0f} Hz", f"{rate - nr['rates'][k_win]:+.0f} Hz vs unedited" if paused else None)
win = st.slider("Inspect neuron at molecular time", 0.0, float(T), float(T) * 0.25, float(T) / (n_win - 1))
k_win = int(round(win / T * (n_win - 1)))
nr = m.run_neuron(mol, cfg, n_win=n_win, keep_trace_at=k_win)
t_win = t[nr["t_idx"]]


# ------------------------------------------------------------------ export
df = pd.DataFrame({"time": t, **{s: mol[s] for s in m.NAMES}})
st.download_button("Download molecular time series (CSV)", df.to_csv(index=False), "ad_molecular.csv")
with st.expander("Antimony model sent to Tellurium"):
    st.code(m.antimony_source(), language="text")
with st.expander("How the coupling works (modelling assumptions)"):
    st.markdown("""
- **Molecular → neuron mapping is my assumption, not from the paper.** The paper gives only biochemical
  concentrations; it contains no electrophysiology.
- Aβ adds excitatory drive (Aβ-linked hyperexcitability): `I = I0·health + g_ab·Aβ/Aβ_ref`.
- Lysosome leakage raises the post-spike reset `d` (more adaptation).
- Active caspase-3 fraction lowers `health` linearly; above the threshold the neuron is silenced (cell death).
- `*` species (intact lysosome pool, pro/active caspase-3) were added to the six curves in Fig. 2b.
""")
