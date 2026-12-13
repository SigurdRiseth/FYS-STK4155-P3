# FYS-STK4155-P3

Network intrusion detection on CICIDS2017: binary (benign or attack) and attack-family classification with logistic regression and a feed-forward neural network (our own implementations) and a random forest (Scikit-Learn).
Coursework for FYS-STK4155 at the University of Oslo (UiO).

## Project structure

```
.
├── src/fys_stk4155_p3/   # importable package — all reusable logic lives here
├── tests/                # pytest test suite, mirrors src/ structure
├── scripts/              # thin runnable entry points (data download, experiments)
├── notebooks/            # EDA, tuning and final evaluation (outputs stripped on commit)
├── data/                 # raw/processed data — gitignored, see data/README.md
├── docs/                 # report, write-up, figures
└── .github/workflows/    # CI: pre-commit hooks + tests on every push/PR
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (pinned in
`.python-version`).

```bash
uv sync                  # installs dependencies + dev tools into .venv
uv run pre-commit install  # enable git hooks (lint, format, nbstripout, mypy, gitleaks)
```

## Development

| Task | Command |
|---|---|
| Run tests (with coverage)         | `make test` |
| Lint                              | `make lint` |
| Format                            | `make format` |
| Type check                        | `make typecheck` |
| Everything                        | `make check` |
| Run all pre-commit hooks manually | `uv run pre-commit run --all-files` |

CI (`.github/workflows/ci.yml`) runs `uv sync --locked` (fails if `uv.lock`
is out of sync with `pyproject.toml`), all pre-commit hooks, and the test
suite on every push and pull request.

## Reproducibility

- Dependencies are pinned via `uv.lock`; always use `uv run`/`uv sync`
  rather than an ad hoc environment.
- Set and log random seeds explicitly wherever randomness is involved
  (train/test splits, weight init, bootstrapping) — don't rely on global
  state.
- Reusable code lives in `src/` and is tested; the notebooks only call it
  and run the experiments.
- Raw data is never committed — `data/README.md` documents how to (re)obtain
  it.

## Reproducing the results

1. Download the data and run `make data`, see `data/README.md`.
2. Run the notebooks in order:

   | Notebook | Writes |
   |---|---|
   | `01_eda.ipynb` | exploratory analysis of the data |
   | `02_logistic.ipynb` | `results/logistic_hyperparameters.json`, `results/{task}/logistic/` |
   | `03_ffnn.ipynb` | `results/ffnn_hyperparameters.json`, `results/{task}/ffnn/` |
   | `04_random_forest.ipynb` | `results/random_forest_hyperparameters.json`, `results/{task}/random_forest/` |
   | `05_final.ipynb` | test results in `results/{task}/final/`, `results/hardware.json` |

   Notebooks 02–04 tune on the training and validation partitions, and 04
   compares against the validation results of 02 and 03. Only 05 loads the
   test partition, using the hyperparameters saved by 02–04.

Figures are written to `docs/figures/` (gitignored) for the report in `docs/main.tex`.

## License

[GPL-3.0-or-later](LICENSE)
