"""Shared setup for the experiment notebooks: data, tuning loop, results and figures.

Every notebook follows the same protocol:

1. ``load_task`` loads a task, optionally on the tuning subsample of the training
   partition, and fits the ``Preprocessor`` on the training data it returns. The test
   partition is only loaded on request, so it cannot be used by accident while tuning.
2. ``grid_search`` fits one model per hyperparameter combination and scores each on the
   full validation partition with ``evaluate_model``.
3. ``save_results`` writes an evaluation, with the git commit and any metadata, to
   ``results/`` as JSON, so the tables in the report are built from files.
4. ``set_plot_style`` and ``save_figure`` give all figures the same SciencePlots IEEE
   style and save them as PDF in ``docs/figures/``.

All models are given the same preprocessed features. The log transform and the
standardisation are monotone in each feature, so they do not change which splits a
tree can make, and the tree-based models can use them too.

LLM-assisted
------------
Tool: Claude (claude-opus-5-5, Claude Code CLI, December 2026)
Role: Wrote the module from the experiment protocol discussed with the author.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sklearn.model_selection import ParameterGrid

from fys_stk4155_p3.data.load import DATA_DIR, ROOT, Task, get_xy, load_splits
from fys_stk4155_p3.data.preprocess import Preprocessor
from fys_stk4155_p3.data.split import tuning_subsample, tuning_weights
from fys_stk4155_p3.evaluation import Evaluation, ProbabilisticClassifier, evaluate_model

logger = logging.getLogger(__name__)

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "docs/figures"


@dataclass
class TaskData:
    """Preprocessed features and targets of one task.

    The feature matrices are float64 arrays with the columns in ``feature_names``. The
    targets are the labels of the task: 0/1 for ``binary``, the family or label names
    otherwise. ``X_test`` and ``y_test`` are None unless the test partition was loaded.
    """

    task: Task
    X_train: NDArray[np.float64]
    y_train: NDArray
    X_val: NDArray[np.float64]
    y_val: NDArray
    X_test: NDArray[np.float64] | None
    y_test: NDArray | None
    feature_names: list[str]
    preprocessor: Preprocessor
    tuning_weights: NDArray[np.float64] | None = None
    """Weights of the training rows that reproduce the class mix of the tuning subsample,
    see ``data.split.tuning_weights``; None when training on the subsample itself."""

    @property
    def classes(self) -> NDArray:
        """Sorted class labels of the training targets, as ``classes_`` of the models."""
        return np.unique(self.y_train)

    def encode(self, y: NDArray) -> NDArray[np.int_]:
        """Index of each label in ``classes``, for models that need integer labels."""
        indices = np.searchsorted(self.classes, y)
        if np.any(indices >= len(self.classes)) or np.any(self.classes[indices] != y):
            raise ValueError("y contains labels that are not in the training targets.")
        return indices


def load_task(
    task: Task,
    *,
    subsample: bool = False,
    test: bool = False,
    data_dir: Path = DATA_DIR,
) -> TaskData:
    """Load and preprocess a task.

    Args:
        task: "binary", "family" or "label", see ``data.load``.
        subsample: Train on the tuning subsample instead of the full training partition.
            The validation and test partitions are always complete.
        test: Also load the test partition. Leave False until the final evaluation.
        data_dir: Directory with the train, validation and test parquet files.

    Returns:
        The preprocessed data, with the ``Preprocessor`` fitted on the training data.
    """
    train, val, test_df = load_splits(data_dir)
    weights = None
    if subsample:
        train = tuning_subsample(train)
    else:
        weights = tuning_weights(train).to_numpy()

    X_train, y_train = get_xy(train, task)
    X_val, y_val = get_xy(val, task)
    preprocessor = Preprocessor().fit(X_train)
    Z_train = preprocessor.transform(X_train)

    X_test = y_test = None
    if test:
        X_test_raw, y_test_series = get_xy(test_df, task)
        X_test = preprocessor.transform(X_test_raw).to_numpy()
        y_test = y_test_series.to_numpy()

    data = TaskData(
        task=task,
        X_train=Z_train.to_numpy(),
        y_train=y_train.to_numpy(),
        X_val=preprocessor.transform(X_val).to_numpy(),
        y_val=y_val.to_numpy(),
        X_test=X_test,
        y_test=y_test,
        feature_names=[str(c) for c in Z_train.columns],
        preprocessor=preprocessor,
        tuning_weights=weights,
    )
    logger.info(
        "Loaded task %r: %d training rows%s, %d validation rows, %s test rows, %d features",
        task,
        len(data.y_train),
        " (tuning subsample)" if subsample else "",
        len(data.y_val),
        "no" if y_test is None else len(y_test),
        len(data.feature_names),
    )
    return data


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Measure the wall-clock time of a block: ``with timer() as t: ...; t["seconds"]``."""
    result = {"seconds": float("nan")}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start


FitFunction = Callable[[dict[str, Any], TaskData], ProbabilisticClassifier]


def grid_search(
    fit: FitFunction,
    grid: Mapping[str, Sequence[Any]],
    data: TaskData,
    *,
    score: str,
) -> pd.DataFrame:
    """Fit and validate one model for every combination of hyperparameters.

    Args:
        fit: Function that builds a model from a dict of hyperparameters, fits it on
            ``data.X_train`` and ``data.y_train`` and returns it.
        grid: Values to try for each hyperparameter, as for Scikit-Learn's
            ``ParameterGrid``.
        data: The task data; the models are scored on the validation partition.
        score: Key of ``Evaluation.summary`` to sort by, highest first, such as
            "pr_auc" for the binary task or "macro_f1" for the family task.

    Returns:
        One row per combination with the hyperparameters, the fit time in seconds, for
        models with early stopping the best epoch and the number of epochs run, and the
        validation metrics, sorted by ``score``. The binary metrics that depend on a
        threshold use the default of 0.5.
    """
    rows = []
    combinations = list(ParameterGrid(grid))
    for i, params in enumerate(combinations, start=1):
        with timer() as fit_time:
            model = fit(dict(params), data)
        evaluation = evaluate_model(model, data.X_val, data.y_val, classes=data.classes)
        summary = evaluation.summary()
        if score not in summary:
            raise KeyError(f"Unknown score {score!r}; choose one of {sorted(summary)}.")
        logger.info(
            "[%d/%d] %s: %s = %.4f (%.1f s)",
            i,
            len(combinations),
            params,
            score,
            summary[score],
            fit_time["seconds"],
        )
        row = {**params, "fit_seconds": fit_time["seconds"]}
        # Models trained with early stopping (NeuralNetworkClassifier): record when the
        # run stopped, to spot runs cut off by the epoch limit (best_epoch == epochs_run).
        best_epoch = getattr(model, "best_epoch", None)
        validation_history = getattr(model, "validation_history", None)
        if best_epoch is not None and validation_history is not None:
            row["best_epoch"] = best_epoch
            row["epochs_run"] = len(validation_history)
        rows.append({**row, **summary})
    return pd.DataFrame(rows).sort_values(score, ascending=False, ignore_index=True)


def git_commit(root: Path = ROOT) -> str:
    """Return the current commit hash, suffixed with -dirty if there are local changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def _to_json(value: Any) -> Any:
    """Convert numpy scalars and arrays for ``json.dumps``."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_results(
    name: str,
    evaluation: Evaluation,
    results_dir: Path = RESULTS_DIR,
    **metadata: Any,
) -> Path:
    """Write an evaluation to ``results_dir/<name>.json``.

    Args:
        name: File name without extension, such as "binary/ffnn/ffnn_val".
        evaluation: The evaluation to save.
        results_dir: Directory to write to.
        **metadata: Anything else to record, such as the hyperparameters, the seed, the
            fit time or the partition.

    Returns:
        The path written to.
    """
    path = results_dir / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "name": name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "metadata": metadata,
        "classes": evaluation.classes,
        "threshold": evaluation.threshold,
        "summary": evaluation.summary(),
        "per_class": evaluation.per_class().reset_index().to_dict(orient="records"),
        "confusion": evaluation.confusion,
    }
    path.write_text(json.dumps(record, indent=2, default=_to_json) + "\n")
    logger.info("Wrote results to %s", path)
    return path


def load_results(name: str, results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Read a record written by ``save_results``."""
    record: dict[str, Any] = json.loads((results_dir / f"{name}.json").read_text())
    return record


def set_plot_style() -> None:
    """Use the SciencePlots IEEE style for all figures.

    The style typesets text with LaTeX and sizes figures for one IEEE column.
    """
    import scienceplots  # noqa: F401  (registers the styles with matplotlib)

    plt.style.use(["science", "ieee"])


def latex_escape(text: str) -> str:
    """Escape the characters LaTeX treats specially, for labels such as feature names.

    The IEEE style typesets all text with LaTeX, where for example the underscore in
    ``Init_Win_bytes_forward`` would start a subscript and fail outside math mode.
    Backslashes and braces are left alone, so the text may still contain LaTeX.
    """
    return re.sub(r"([_%&#$])", r"\\\1", text)


def save_figure(fig: Figure, name: str, figures_dir: Path = FIGURES_DIR) -> Path:
    """Save a figure as ``figures_dir/<name>.pdf`` for the report."""
    path = figures_dir / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    logger.info("Wrote figure to %s", path)
    return path
