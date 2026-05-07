# timeseries-experiment-pipeline

A reproducible, containerised workflow for ingesting noisy tabular and time-series data, running baseline and deep-learning experiments, and comparing results with a structured summary.

---

## Features

- **Flexible data ingestion**: load CSV, Parquet, or generate synthetic data with one line
- **Composable transforms**: detrending, differencing, min-max / z-score normalisation, sliding-window reshaping; all invertible and chainable in a `Pipeline`
- **Time-aware splits**: ratio-based, date-based, or walk-forward (expanding-window) cross-validation
- **Baseline models**: Moving Average, OLS Linear Regression, ARIMA (via statsmodels)
- **PyTorch LSTM**: multi-layer LSTM with dropout, early stopping, and checkpoint save/load
- **Experiment runner**: config-driven, fully reproducible; writes predictions, metrics, and plots automatically
- **Metrics**: MAE, RMSE, MAPE, sMAPE, MSE, R²
- **Docker**: one-command experiment execution and test run

---

## Project layout

```
timeseries-experiment-pipeline/
├── configs/                        # YAML experiment configs
│   ├── lstm_experiment.yaml
│   ├── baselines_csv.yaml
│   └── walk_forward_cv.yaml
├── src/
│   ├── data/
│   │   ├── loaders.py              # CSV / Parquet / Synthetic loaders
│   │   ├── transforms.py           # MinMax, Standard, Detrend, Diff, Window, Pipeline
│   │   └── splits.py               # TimeSeriesSplitter (ratio / date / walk-forward)
│   ├── models/
│   │   ├── base.py                 # BaseModel + ModelOutput
│   │   ├── baselines.py            # MovingAverage, LinearRegression, ARIMA
│   │   └── lstm.py                 # PyTorch LSTM + TimeSeriesDataset
│   ├── experiments/
│   │   ├── config.py               # Dataclass configs + YAML serialisation
│   │   ├── runner.py               # ExperimentRunner orchestrator
│   │   └── summary.py              # ExperimentSummary (table, CSV, JSON, Markdown)
│   └── utils/
│       ├── metrics.py              # mae, rmse, mape, smape, r2, compute_metrics
│       └── visualization.py        # prediction plots, metric bar charts, loss curves
├── tests/
│   ├── test_loaders.py
│   ├── test_transforms.py
│   ├── test_splits.py
│   ├── test_models.py
│   ├── test_metrics.py
│   └── test_experiment.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Local (virtualenv)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the LSTM experiment on synthetic data
PYTHONPATH=. python -c "
from src.experiments.config import ExperimentConfig
from src.experiments.runner import ExperimentRunner

cfg = ExperimentConfig.from_yaml('configs/lstm_experiment.yaml')
runner = ExperimentRunner(cfg)
summary = runner.run()
summary.print_table()
"
```

### 2. Docker

```bash
# Build the image
docker compose build

# Run the default experiment (lstm_experiment.yaml)
docker compose up experiments

# Run a different config
EXPERIMENT_CONFIG=configs/baselines_csv.yaml docker compose up experiments

# Run the test suite
docker compose run --rm tests
```

### 3. Run tests locally

```bash
PYTHONPATH=. pytest tests/ -v --tb=short
```

---

## Writing your own experiment

Create a YAML config (copy `configs/lstm_experiment.yaml` as a starting point):

```yaml
name: my_experiment
seed: 42
output_dir: outputs

data:
  format: csv               # csv | parquet | synthetic
  path: data/my_data.csv
  datetime_col: timestamp
  target_col: value

transforms:
  normalize: standard       # standard | minmax | none
  detrend: false
  input_len: 48
  target_len: 1

split:
  train_frac: 0.70
  val_frac: 0.15

models:
  - type: LSTM
    name: LSTM_128
    params:
      hidden_size: 128
      n_layers: 2
      max_epochs: 100

metrics: [mae, rmse, mape]
save_predictions: true
plot: true
```

Then run it:

```bash
PYTHONPATH=. python -c "
from src.experiments.config import ExperimentConfig
from src.experiments.runner import ExperimentRunner
runner = ExperimentRunner(ExperimentConfig.from_yaml('configs/my_experiment.yaml'))
runner.run().print_table()
"
```

---

## Available transforms

| Class | Description |
|---|---|
| `MinMaxScaler` | Scale features to [0, 1] (or custom range) |
| `StandardScaler` | Zero-mean, unit-variance normalisation |
| `Detrend` | Subtract a polynomial trend (degree configurable) |
| `DifferenceTransform` | n-th order differencing |
| `SlidingWindowTransform` | Reshape series into (X, y) window arrays |
| `Pipeline` | Chain any of the above; supports `inverse_transform` |

## Available models

| Class | Config type key | Notes |
|---|---|---|
| `MovingAverageModel` | `MovingAverage` | Param: `window` |
| `LinearRegressionModel` | `LinearRegression` | OLS on flattened window |
| `ARIMAModel` | `ARIMA` | Requires statsmodels; falls back gracefully |
| `LSTMModel` | `LSTM` | Multi-layer LSTM; params: `hidden_size`, `n_layers`, `dropout`, `horizon`, `lr`, `batch_size`, `max_epochs`, `patience` |

## Available metrics

`mae`, `rmse`, `mape`, `smape`, `mse`, `r2`

---

## Outputs

After a run, results appear under `outputs/<experiment_name>/`:

```
outputs/lstm_synthetic/
├── summary.csv                 # per-model metrics table
├── predictions_LSTM_64.csv     # actual vs predicted
├── predictions_LinearRegression.csv
└── metrics_comparison.png      # bar chart (if plot=true)
```

---

## Tech stack

- **Python 3.11**
- **Pandas** for data manipulation
- **PyTorch** for the LSTM model
- **statsmodels** for ARIMA baselines
- **matplotlib** for visualisation
- **pytest** for testing
- **Docker / Docker Compose** for reproducible containerised execution
