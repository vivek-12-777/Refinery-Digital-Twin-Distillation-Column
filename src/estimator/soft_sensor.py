"""
Soft sensor layer.

On a real column, tray/product composition is expensive and slow to
measure directly (lab samples or a gas chromatograph that cycles
every few minutes). Temperature is cheap and fast. Since temperature
and composition are physically linked through the bubble point, a
calibration curve built from the physics model lets us *infer*
composition from temperature in real time — this is a standard
industrial "soft sensor" / inferential sensor pattern.

This module also includes a light anomaly detector: it compares a
sensor's reading against the twin's expected value and flags when the
residual grows past a threshold, which is how you'd catch drift or a
stuck sensor in production.
"""

import numpy as np


def composition_from_temperature(T, T_light=50.0, T_heavy=120.0):
    """
    Invert the linear temperature<->composition proxy used in
    DistillationColumn.temperature_profile. In a real deployment this
    calibration curve would come from plant data or a rigorous VLE
    model, not a closed-form inverse — but the linear proxy keeps this
    example self-contained and easy to validate.
    """
    x = (T_heavy - T) / (T_heavy - T_light)
    return np.clip(x, 0.0, 1.0)


class EWMAFilter:
    """Exponentially weighted moving average, for smoothing noisy sensor streams."""

    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self._value = None

    def update(self, new_reading):
        if self._value is None:
            self._value = new_reading
        else:
            self._value = self.alpha * new_reading + (1 - self.alpha) * self._value
        return self._value

    def reset(self):
        self._value = None


class ResidualAnomalyDetector:
    """
    Flags a sensor as anomalous when |measured - expected| exceeds a
    threshold for several consecutive samples (avoids false alarms
    from single noisy readings).
    """

    def __init__(self, threshold=3.0, patience=5):
        self.threshold = threshold
        self.patience = patience
        self._strikes = 0

    def check(self, measured, expected):
        residual = abs(measured - expected)
        if residual > self.threshold:
            self._strikes += 1
        else:
            self._strikes = 0
        return self._strikes >= self.patience, residual

    def reset(self):
        self._strikes = 0


class SoftSensorSuite:
    """Runs EWMA smoothing + composition inference + anomaly detection
    over every temperature sensor on the column."""

    def __init__(self, n_states, T_light=50.0, T_heavy=120.0,
                 ewma_alpha=0.3, anomaly_threshold=3.0, anomaly_patience=5):
        self.T_light = T_light
        self.T_heavy = T_heavy
        self.filters = [EWMAFilter(ewma_alpha) for _ in range(n_states)]
        self.detectors = [ResidualAnomalyDetector(anomaly_threshold, anomaly_patience)
                           for _ in range(n_states)]

    def process(self, raw_temps, expected_temps):
        """
        Returns:
            smoothed_temps   : EWMA-filtered temperature readings
            inferred_x       : composition inferred from smoothed temps
            anomaly_flags    : bool array, True where a sensor looks faulty
            residuals        : |raw - expected| per sensor
        """
        n = len(raw_temps)
        smoothed = np.empty(n)
        anomalies = np.empty(n, dtype=bool)
        residuals = np.empty(n)

        for i in range(n):
            smoothed[i] = self.filters[i].update(raw_temps[i])
            anomalies[i], residuals[i] = self.detectors[i].check(raw_temps[i], expected_temps[i])

        inferred_x = composition_from_temperature(smoothed, self.T_light, self.T_heavy)
        return smoothed, inferred_x, anomalies, residuals
