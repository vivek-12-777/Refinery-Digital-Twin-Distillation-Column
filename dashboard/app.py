"""
Interactive dashboard for the refinery distillation column digital twin.

Run with:
    streamlit run dashboard/app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from model.column import DistillationColumn
from sensors.virtual_sensors import SensorSuite
from estimator.soft_sensor import SoftSensorSuite

st.set_page_config(page_title="Refinery Column Digital Twin", layout="wide")
st.title("Distillation Column Digital Twin")
st.caption("Physics-based simulation of a binary distillation column, "
           "with virtual sensors and a temperature-based soft sensor "
           "for composition.")

# ---------------------------------------------------------------- Sidebar
st.sidebar.header("Column configuration")
N_trays = st.sidebar.slider("Number of trays", 8, 25, 15)
feed_stage = st.sidebar.slider("Feed tray", 2, N_trays - 1, min(8, N_trays - 2))
alpha = st.sidebar.slider("Relative volatility (α)", 1.2, 5.0, 2.5, 0.1)

st.sidebar.header("Operating inputs")
F = st.sidebar.slider("Feed rate F [kmol/time]", 50.0, 200.0, 100.0, 5.0)
zF = st.sidebar.slider("Feed composition zF", 0.05, 0.95, 0.5, 0.01)
L = st.sidebar.slider("Reflux flow L [kmol/time]", 50.0, 300.0, 150.0, 5.0)
V = st.sidebar.slider("Boilup vapor V [kmol/time]", 50.0, 350.0, 200.0, 5.0)

st.sidebar.header("Fault injection")
inject_fault = st.sidebar.checkbox("Inject a sensor drift fault")
fault_stage = st.sidebar.slider("Faulty sensor (stage index)", 0, N_trays + 1, 3) \
    if inject_fault else None

run = st.sidebar.button("Run simulation", type="primary")

if V <= L:
    st.sidebar.warning("V must exceed L (distillate flow D = V - L would be negative).")

# ---------------------------------------------------------------- Simulation
if run and V > L:
    with st.spinner("Solving column ODEs..."):
        column = DistillationColumn(N_trays=N_trays, feed_stage=feed_stage, alpha=alpha)
        x0 = column.run_to_steady_state(F, zF, L, V, t_max=800)

        sensors = SensorSuite(column, temp_noise_std=0.3, seed=1)
        soft_sensors = SoftSensorSuite(column.n_states, ewma_alpha=0.3,
                                         anomaly_threshold=2.5, anomaly_patience=4)
        if inject_fault:
            sensors.inject_fault(fault_stage, fault_type="drift",
                                   start_time=50.0, drift_rate=0.08)

        t_eval = np.arange(0, 200, 1.0)
        from scipy.integrate import solve_ivp
        sol = solve_ivp(lambda t, x: column.rhs(t, x, F, zF, L, V),
                         (0, 200), x0, t_eval=t_eval, method="BDF", rtol=1e-7, atol=1e-9)

        rows = []
        for k, t in enumerate(sol.t):
            x_state = sol.y[:, k]
            true_temps = column.temperature_profile(x_state)
            raw_temps = sensors.read_temperatures(t, x_state)
            smoothed, inferred_x, anomalies, residuals = soft_sensors.process(raw_temps, true_temps)
            rows.append({"t": t, "x_B": x_state[0], "x_D": x_state[-1],
                          "x_B_inferred": inferred_x[0], "x_D_inferred": inferred_x[-1],
                          "any_anomaly": bool(np.any(anomalies))})
        df = pd.DataFrame(rows)

    st.session_state["df"] = df
    st.session_state["final_state"] = sol.y[:, -1]
    st.session_state["column"] = column

# ---------------------------------------------------------------- Display
if "df" in st.session_state:
    df = st.session_state["df"]
    final_state = st.session_state["final_state"]
    column = st.session_state["column"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Bottoms purity (x_B)", f"{final_state[0]:.4f}")
    col2.metric("Distillate purity (x_D)", f"{final_state[-1]:.4f}")
    col3.metric("Anomaly detected", "Yes" if df["any_anomaly"].any() else "No")

    tab1, tab2, tab3 = st.tabs(["Composition profile", "Time trends", "Soft sensor vs truth"])

    with tab1:
        fig, ax = plt.subplots(figsize=(5, 6))
        ax.plot(final_state, np.arange(len(final_state)), marker="o")
        ax.set_xlabel("Light-key mole fraction")
        ax.set_ylabel("Stage (0=reboiler, top=drum)")
        ax.set_title("Steady-state composition profile")
        ax.grid(alpha=0.3)
        st.pyplot(fig)

    with tab2:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df["t"], df["x_B"], label="Bottoms x_B (true)")
        ax.plot(df["t"], df["x_D"], label="Distillate x_D (true)")
        ax.set_xlabel("Time")
        ax.set_ylabel("Composition")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)

    with tab3:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df["t"], df["x_D"], label="x_D true", linewidth=2)
        ax.plot(df["t"], df["x_D_inferred"], label="x_D inferred (soft sensor)",
                linestyle="--")
        ax.set_xlabel("Time")
        ax.set_ylabel("Distillate composition")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        if inject_fault:
            st.info(f"Fault injected on sensor at stage {fault_stage} starting t=50. "
                    "Watch for divergence between true and inferred composition, and "
                    "check the anomaly flag above.")
else:
    st.info("Configure the column in the sidebar and click **Run simulation**.")
