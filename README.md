# Refinery Digital Twin — Distillation Column

A physics-based digital twin of a binary distillation column (the kind of
fractionation unit found in a refinery, e.g. a debutanizer/depropanizer),
built from first-principles mass balances rather than a black-box model.

The project has three layers, mirroring how a real plant's instrumentation
and analytics stack is structured:

```
┌─────────────────────┐      ┌──────────────────────┐      ┌───────────────────────┐
│   Physics core       │ ───► │   Virtual sensors      │ ───► │   Soft sensor /         │
│   (the "twin")        │      │   (noise, drift,        │      │   anomaly detector       │
│   src/model/          │      │   faults)                │      │   src/estimator/          │
│                        │      │   src/sensors/            │      │                           │
│   ODE model of tray-   │      │                          │      │   Infers composition      │
│   by-tray composition │      │   Cheap, fast             │      │   from cheap temperature  │
│   dynamics             │      │   temperature readings   │      │   readings, flags drift   │
└─────────────────────┘      └──────────────────────┘      └───────────────────────┘
                                                                          │
                                                                          ▼
                                                              ┌───────────────────────┐
                                                              │   Streamlit dashboard   │
                                                              │   dashboard/app.py       │
                                                              └───────────────────────┘
```

## Why this design

Real refinery columns are usually **not** instrumented with fast, direct
composition analyzers — gas chromatographs are slow (minutes per sample) and
expensive. What's cheap and fast is tray *temperature*. Since temperature and
composition are linked through the column's vapor-liquid equilibrium, plants
commonly infer composition from temperature in real time. That's the
"digital twin" story here:

1. **Physics core** — solves the true, unmeasured internal state of the
   column (every tray's composition) by integrating mass balance ODEs.
2. **Virtual sensors** — sample only what a real column would actually have
   sensors for (temperatures), with realistic noise, and can simulate faults
   (drift, stuck readings, spikes).
3. **Soft sensor** — reconstructs the *unmeasured* composition from the
   *measured* temperature, and flags when a sensor's behavior no longer
   matches what the physics model expects (a basic anomaly detector).

## The physics

Binary distillation under the Constant Molar Overflow (CMO) assumption,
tray-by-tray:

- Vapor-liquid equilibrium via constant relative volatility:
  `y = αx / (1 + (α-1)x)`
- Mass balance ODE per tray, reboiler, and reflux drum (see
  `src/model/column.py` docstring for the full derivation)
- Manipulated inputs: reflux flow `L` and boilup vapor `V` (the classic
  "LV" control structure), plus feed rate `F` and feed composition `zF`
  as disturbances
- Validated in `tests/test_column.py`: mass balance closes at steady
  state, the composition profile is monotonic up the column, and
  increasing reflux improves product purity — all textbook checks

## Project layout

```
refinery-digital-twin/
├── src/
│   ├── model/column.py         # ODE physics model (the twin itself)
│   ├── sensors/virtual_sensors.py   # noisy/faultable sensor simulation
│   ├── estimator/soft_sensor.py     # temperature -> composition inference
│   └── simulator.py             # runs a full scenario, saves CSVs
├── dashboard/app.py              # interactive Streamlit UI
├── tests/test_column.py          # physics validation tests
├── requirements.txt
└── README.md
```

## Running it

```bash
pip install -r requirements.txt

# Run a scripted scenario (reflux step change + feed disturbance +
# an injected sensor fault), saving results to outputs/
python src/simulator.py

# Run the test suite
pytest tests/
# (or, with no pytest installed: python tests/test_column.py)

# Launch the interactive dashboard
streamlit run dashboard/app.py
```

## What the dashboard shows

- Live steady-state composition profile up the column
- Time trends of bottoms/distillate purity as you change inputs
- Soft-sensor inferred composition plotted against the true (physics)
  composition, with an optional fault injection to see the divergence

## Extending this project

- Swap the linear temperature proxy for a rigorous bubble-point (Antoine
  equation) calculation
- Replace the EWMA soft sensor with a Kalman filter or a small neural
  network trained on the physics model's own outputs (hybrid twin)
- Add a PID controller on distillate purity to close the loop
- Move from binary to multicomponent VLE for a more realistic refinery cut
