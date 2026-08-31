# N-BEATS–PPO MMC-DSTATCOM Reproducibility Code

Reproducibility repository for the manuscript **“Power Quality Enhancement in PV-Based Smart Grids Using Energy-Efficient MMC-DSTATCOM Controlled by N-BEATS–PPO.”**

This repository is deliberately flat: all files are stored in the repository root, with no nested folders and no license file. It implements a reviewer-oriented reproduction of the computational pipeline described in the manuscript: PV/grid data preparation, N-BEATS multi-horizon forecasting, forecast-informed PPO control, a control-oriented MMC-DSTATCOM environment, baseline controllers, repeated-seed statistics, sensitivity studies, communication-latency analysis, and deployment-complexity proxies.

## Scientific scope and transparency

The manuscript reports MATLAB/Simulink–Python co-simulation, approximately 72,000 historical PV/grid samples, an N-BEATS forecasting layer, PPO modulation control, a 415-V/50-Hz distribution feeder, a 20-kW PV system, five MMC submodules per arm, and a nominal 10-kHz switching frequency. The manuscript files supplied for repository construction did **not** include the original 72,000-row study dataset or the original Simulink `.slx` switching model. Consequently, this archive does not fabricate those missing research assets.

Two execution modes are supported:

- `demo`: deterministic synthetic stress data generated from the numerical ranges documented in the manuscript. This verifies the code path and supports sensitivity/ablation experiments.
- `paper`: requires the original study CSV supplied explicitly by the researcher.

The reduced-order Python plant is a reproducibility surrogate for control/AI testing, not a claim of switching-level hardware fidelity. `matlab_cosim_server.m` and `cosim_bridge.py` provide a transparent interface that can be connected to the original Simulink plant when available.

## Repository files

| File | Purpose |
|---|---|
| `README.md` | Reproduction guide and scope statement |
| `requirements.txt` | Pinned Python dependencies |
| `config.yaml` | Canonical electrical, forecasting, PPO and evaluation settings |
| `reproduce_all.py` | One-command orchestration |
| `data_pipeline.py` | Dataset validation, split, windowing and demo stress-data generation |
| `nbeats_forecaster.py` | Residual N-BEATS-style multi-horizon forecaster |
| `mmc_dstatcom_env.py` | Forecast-informed control-oriented Gymnasium environment |
| `ppo_controller.py` | PPO training/evaluation/checkpointing |
| `baseline_controllers.py` | PI, MDNSOGI-style, MPC-approx and forecast-assisted baselines |
| `experiment_suite.py` | Common scenarios, metrics, robustness and scalability evaluation |
| `statistical_validation.py` | Repeated seeds, bootstrap 95% CI and paired testing |
| `sensitivity_analysis.py` | Horizon, update interval, latency, packet loss and PPO sensitivity |
| `deployment_analysis.py` | Parameter count, inference latency, switching/loss/thermal proxies |
| `cosim_bridge.py` | Timestamped newline-JSON TCP bridge |
| `matlab_cosim_server.m` | MATLAB-side reference co-simulation server |
| `test_reproducibility.py` | Deterministic smoke/consistency tests |
| `CITATION.cff` | Citation metadata; DOI intentionally absent until archival deposition |
| `.zenodo.json` | Zenodo-ready metadata without an invented DOI |
| `.gitignore` | Generated-output exclusions |

## Canonical configuration

A single `config.yaml` resolves numerical inconsistencies that occur across manuscript sections. It does not hard-code headline performance as output. Metrics are measured from each executed run.

Key defaults include:

- Grid: 415 V line-line, 50 Hz.
- PV rating: 20 kW.
- MMC: five submodules per arm.
- Nominal converter switching frequency: 10 kHz.
- Dataset target length: 72,000 samples at 1 s interval.
- N-BEATS lookback: 60 samples; horizon: 20 samples.
- Forecast refresh: 5 s.
- PPO: learning rate `3e-4`, discount `0.99`, clip `0.2`, batch size `128`.
- Reward coefficients: THD `0.60`, voltage `0.30`, reactive-power error `0.10`, with additional smaller penalties for capacitor imbalance and switching effort.

## Install

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Reviewer smoke test

```bash
python test_reproducibility.py
```

Compact end-to-end run:

```bash
python reproduce_all.py --mode demo --quick
```

Full demo run:

```bash
python reproduce_all.py --mode demo
```

## Paper-data mode

Minimum CSV columns:

```text
timestamp,pv_power_kw,irradiance_wm2,temperature_c,vrms_pu,thd_pct,q_error_pu,load_pu
```

Optional columns:

```text
frequency_hz,h3_pct,h5_pct,h7_pct,vdc_v,power_factor
```

Run:

```bash
python reproduce_all.py --mode paper --data paper_data.csv
```

The loader fails explicitly if required columns are missing or malformed.

## Forecast model

The N-BEATS implementation uses residual backcast/forecast blocks over multivariate grid/PV inputs. The default target vector is:

```text
[pv_power_kw, vrms_pu, thd_pct, q_error_pu]
```

Standalone training:

```bash
python nbeats_forecaster.py --config config.yaml --mode demo --quick
```

## PPO state and reward

The controller observes measured and forecast-informed quantities including PCC voltage, THD, reactive-power error, DC-link state, capacitor imbalance, PV power, selected harmonic components and forecast values.

The reward is implemented as:

```text
reward =
    - w_thd       * J_thd
    - w_voltage   * J_voltage
    - w_reactive  * J_q
    - w_balance   * J_capacitor_balance
    - w_switching * J_control_change
    + w_pf        * J_power_factor
```

`gamma_rl` is reserved exclusively for the RL discount factor to avoid ambiguity with engineering reward coefficients.

## Baselines

`baseline_controllers.py` provides common-condition comparisons against:

- PI,
- MDNSOGI-style fixed-structure harmonic compensation,
- finite-action MPC approximation,
- forecast-assisted PI,
- DQN (full evaluation mode),
- SAC (full evaluation mode),
- LSTM-assisted predictive control (full evaluation mode).

The repository labels approximations as approximations and does not claim they are source-code-identical to unavailable external implementations.

## Statistical validation

```bash
python statistical_validation.py --config config.yaml --quick
```

Outputs include mean, standard deviation, median, bootstrap 95% confidence intervals, paired differences and paired t-tests when SciPy is available.

## Forecast-horizon study

```bash
python sensitivity_analysis.py --study horizon --quick
```

Default horizons are 5, 10, 20 and 30 seconds. The study reports forecasting errors rather than assuming that a longer horizon is always beneficial.

## Communication overhead

```bash
python sensitivity_analysis.py --study latency --quick
```

Default one-way delay settings are 0, 5, 10, 20, 50 and 100 ms. Packet-loss sensitivity is also supported.

## Converter burden and deployment proxies

```bash
python deployment_analysis.py --quick
```

The script reports N-BEATS parameter count, approximate FP32 model size, inference latency, switching-effort index, estimated switching-event rate, conduction-loss proxy, switching-loss proxy and first-order thermal-rise proxy. These quantities are explicitly simulation estimates and are not represented as physical calorimetric or junction-temperature measurements.

## MATLAB–Python co-simulation

Start MATLAB:

```matlab
matlab_cosim_server
```

Then run the Python client:

```bash
python cosim_bridge.py --host 127.0.0.1 --port 50007 --steps 100
```

The protocol uses newline-delimited JSON with sequence identifiers and timestamps so round-trip latency and timeouts can be measured.

## Robustness and scalability

The environment supports voltage sag/swell, harmonic bursts, load steps, PV drops, sensor noise, delayed actions and dropped commands. The experiment suite also evaluates 1, 2, 4 and 8 coordinated compensator units as a simulation-only scalability study.

## Code Availability wording after Zenodo archival

After an actual release is archived, replace the placeholders only with the assigned DOI and public URL:

> **Code Availability:** The source code used to implement the N-BEATS forecasting module, PPO-based MMC-DSTATCOM control, baseline comparisons, statistical evaluation, sensitivity analysis, robustness experiments and MATLAB–Python co-simulation interface is publicly archived in Zenodo at DOI: `<DOI>` and mirrored at `<URL>`. The archive contains the configuration required to reproduce the computational experiments. Paper-data reproduction requires the original dataset described in the manuscript; synthetic demonstration data are explicitly labelled and are not presented as experimental measurements.

## DOI policy

No DOI is included in this repository at creation time. A DOI should be inserted only after the final release is deposited in a recognized DOI-assigning repository such as Zenodo.
