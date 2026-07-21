"""
Ties the physics twin, virtual sensors, and soft-sensor estimator
together into one runnable scenario, and saves the results to CSV
so they can be plotted or fed into the dashboard.

Run directly:
    python src/simulator.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from model.column import DistillationColumn
from sensors.virtual_sensors import SensorSuite
from estimator.soft_sensor import SoftSensorSuite


def input_schedule(t):
    """
    Demo scenario:
      t < 100   : steady operation
      t = 100   : reflux ratio step up (L increases) -> higher purity
      t = 250   : feed composition disturbance (zF drops)
    """
    F = 100.0
    zF = 0.5 if t < 250 else 0.42
    L = 150.0 if t < 100 else 165.0
    V = 200.0
    return F, zF, L, V


def run_scenario(t_final=400.0, dt_sample=1.0, fault_sensor_index=None,
                  fault_start=300.0, seed=42):
    column = DistillationColumn(N_trays=15, feed_stage=8, alpha=2.5,
                                  tray_holdup=10.0, reboiler_holdup=100.0,
                                  drum_holdup=100.0)

    # Start from the steady state for the initial input conditions
    F0, zF0, L0, V0 = input_schedule(0.0)
    x0 = column.run_to_steady_state(F0, zF0, L0, V0, t_max=800)

    sensors = SensorSuite(column, temp_noise_std=0.3, seed=seed)
    soft_sensors = SoftSensorSuite(column.n_states, T_light=50.0, T_heavy=120.0,
                                     ewma_alpha=0.3, anomaly_threshold=2.5, anomaly_patience=4)

    if fault_sensor_index is not None:
        sensors.inject_fault(fault_sensor_index, fault_type="drift",
                               start_time=fault_start, drift_rate=0.05)

    t_eval = np.arange(0, t_final + dt_sample, dt_sample)

    def wrapped_rhs(t, x):
        F, zF, L, V = input_schedule(t)
        return column.rhs(t, x, F, zF, L, V)

    sol = solve_ivp(wrapped_rhs, (0, t_final), x0, t_eval=t_eval,
                     method="BDF", rtol=1e-7, atol=1e-9)

    records = []
    for k, t in enumerate(sol.t):
        x_state = sol.y[:, k]
        true_temps = column.temperature_profile(x_state)
        raw_temps = sensors.read_temperatures(t, x_state)
        smoothed, inferred_x, anomalies, residuals = soft_sensors.process(raw_temps, true_temps)

        F, zF, L, V = input_schedule(t)
        records.append({
            "t": t, "F": F, "zF": zF, "L": L, "V": V,
            "x_B_true": x_state[0], "x_D_true": x_state[-1],
            "x_B_inferred": inferred_x[0], "x_D_inferred": inferred_x[-1],
            "T_reboiler_raw": raw_temps[0], "T_drum_raw": raw_temps[-1],
            "any_anomaly": bool(np.any(anomalies)),
            "n_anomalous_sensors": int(np.sum(anomalies)),
        })

    df = pd.DataFrame(records)

    # Full tray composition profile at the final timestep, for a snapshot plot
    final_profile = pd.DataFrame({
        "stage": np.arange(0, column.n_states),
        "x_true": sol.y[:, -1],
    })

    return df, final_profile, column


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    df, final_profile, column = run_scenario(fault_sensor_index=3, fault_start=300.0)

    df.to_csv(os.path.join(out_dir, "scenario_timeseries.csv"), index=False)
    final_profile.to_csv(os.path.join(out_dir, "final_profile.csv"), index=False)

    print(df.tail(10).to_string(index=False))
    print(f"\nSaved {len(df)} rows to outputs/scenario_timeseries.csv")
    print(f"Anomaly flagged at any point: {df['any_anomaly'].any()}")
    first_anomaly = df[df["any_anomaly"]].head(1)
    if not first_anomaly.empty:
        print(f"First anomaly detected at t={first_anomaly['t'].values[0]:.1f} "
              f"(fault was injected at t=300 on sensor 3)")
