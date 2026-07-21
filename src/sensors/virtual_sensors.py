"""
Virtual sensors sit between the "true" physics state (the digital
twin) and the outside world. Real refinery instrumentation is noisy,
samples slower than the process moves, and occasionally drifts or
fails outright — this module reproduces that so the estimator layer
has something realistic to work with.

Composition analyzers (gas chromatographs) are slow and expensive in
real plants, so real columns are usually only instrumented with fast,
cheap temperature sensors. That asymmetry is intentional here: it's
the reason a soft sensor (estimator/soft_sensor.py) is useful at all.
"""

import numpy as np


class VirtualSensor:
    def __init__(self, name, noise_std=0.0, sample_interval=1.0, seed=None):
        self.name = name
        self.noise_std = noise_std
        self.sample_interval = sample_interval
        self.rng = np.random.default_rng(seed)

        # Fault state
        self._fault_type = None
        self._fault_start = None
        self._stuck_value = None
        self._drift_rate = 0.0

    # ------------------------------------------------------------------
    def inject_fault(self, fault_type, start_time, drift_rate=0.0, stuck_value=None):
        """
        fault_type: 'drift' | 'stuck' | 'spike' | None (clears fault)
        start_time: simulation time the fault begins
        drift_rate: units/time for a 'drift' fault
        stuck_value: value to freeze at for a 'stuck' fault
        """
        self._fault_type = fault_type
        self._fault_start = start_time
        self._drift_rate = drift_rate
        self._stuck_value = stuck_value

    def clear_fault(self):
        self._fault_type = None

    # ------------------------------------------------------------------
    def read(self, t, true_value):
        """Return a simulated sensor reading of `true_value` at time t."""
        reading = true_value + self.rng.normal(0.0, self.noise_std)

        if self._fault_type and t >= self._fault_start:
            elapsed = t - self._fault_start
            if self._fault_type == "drift":
                reading += self._drift_rate * elapsed
            elif self._fault_type == "stuck":
                reading = self._stuck_value if self._stuck_value is not None else reading
            elif self._fault_type == "spike":
                if self.rng.random() < 0.05:
                    reading += self.rng.choice([-1, 1]) * 5 * self.noise_std

        return reading


class SensorSuite:
    """Convenience wrapper managing all sensors on the column."""

    def __init__(self, column, temp_noise_std=0.3, seed=42):
        self.column = column
        rng = np.random.default_rng(seed)
        # One temperature sensor per tray + reboiler + drum
        n = column.n_states
        self.temp_sensors = [
            VirtualSensor(f"T_{i}", noise_std=temp_noise_std,
                           seed=int(rng.integers(0, 1_000_000)))
            for i in range(n)
        ]

    def read_temperatures(self, t, x_state, T_light=50.0, T_heavy=120.0):
        true_temps = self.column.temperature_profile(x_state, T_light, T_heavy)
        return np.array([s.read(t, true_temps[i]) for i, s in enumerate(self.temp_sensors)])

    def inject_fault(self, sensor_index, **kwargs):
        self.temp_sensors[sensor_index].inject_fault(**kwargs)
