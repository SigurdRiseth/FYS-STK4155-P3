"""Tests of the shared experiment setup.

LLM-assisted
------------
Tool: Claude (claude-opus-5-5, Claude Code CLI, December 2026)
Role: Wrote the tests (project 3).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from xgboost import XGBClassifier

from fys_stk4155_p3.data.preprocess import FLAG_COLUMNS
from fys_stk4155_p3.evaluation import evaluate_model
from fys_stk4155_p3.experiment import (
    TaskData,
    grid_search,
    latex_escape,
    load_results,
    load_task,
    save_figure,
    save_results,
    timer,
)
from fys_stk4155_p3.models.logistic import LogisticRegression
from fys_stk4155_p3.optimization.optimizers import Adam

FAMILIES = {"BENIGN": "BENIGN", "DoS Hulk": "DoS", "PortScan": "PortScan"}


def make_partition(n: int, seed: int) -> pd.DataFrame:
    """Cleaned-like partition where the flow duration separates benign from attacks."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(list(FAMILIES), n, p=[0.6, 0.25, 0.15])
    attack = labels != "BENIGN"
    data: dict[str, object] = {
        "Destination Port": rng.choice([53, 80], n),
        "Flow Duration": np.where(attack, 10**6, 10**2) * rng.integers(1, 10, n),
        "Flow Bytes/s": rng.uniform(0, 1e6, n),
        "Init_Win_bytes_forward": rng.choice([-1, 255, 8192], n),
        "Init_Win_bytes_backward": rng.choice([-1, 0, 229], n),
        "min_seg_size_forward": rng.choice([20, 32], n),
        **{flag: rng.integers(0, 2, n) for flag in FLAG_COLUMNS},
        "Label": labels,
        "is_attack": attack.astype("int8"),
        "attack_family": [FAMILIES[label] for label in labels],
    }
    return pd.DataFrame(data, index=pd.Index(rng.permutation(10 * n)[:n], name="row_id"))


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    for seed, name in enumerate(("train", "val", "test")):
        make_partition(300 if name == "train" else 100, seed).to_parquet(
            tmp_path / f"{name}.parquet"
        )
    return tmp_path


def test_load_task_preprocesses_and_hides_test(data_dir: Path) -> None:
    data = load_task("family", data_dir=data_dir)

    assert data.X_train.shape == (300, len(data.feature_names))
    assert data.X_val.shape == (100, len(data.feature_names))
    assert data.X_train.dtype == np.float64
    assert "Destination Port" not in data.feature_names
    assert data.X_test is None and data.y_test is None
    assert data.classes.tolist() == ["BENIGN", "DoS", "PortScan"]
    np.testing.assert_allclose(
        data.X_train[:, data.feature_names.index("Flow Duration")].mean(), 0.0, atol=1e-12
    )


def test_load_task_with_test_and_subsample(data_dir: Path) -> None:
    data = load_task("binary", subsample=True, test=True, data_dir=data_dir)

    assert data.X_test is not None and data.y_test is not None
    assert data.X_test.shape == (100, len(data.feature_names))
    assert set(np.unique(data.y_test)) <= {0, 1}


def test_encode_maps_labels_to_class_indices(data_dir: Path) -> None:
    data = load_task("family", data_dir=data_dir)

    codes = data.encode(data.y_val)
    np.testing.assert_array_equal(data.classes[codes], data.y_val)
    with pytest.raises(ValueError, match="not in the training targets"):
        data.encode(np.array(["Bot"]))


def fit_logistic(params: dict, data: TaskData) -> SkLogisticRegression:
    return SkLogisticRegression(max_iter=500, **params).fit(data.X_train, data.y_train)


def test_grid_search_scores_every_combination(data_dir: Path) -> None:
    data = load_task("binary", data_dir=data_dir)
    results = grid_search(fit_logistic, {"C": [0.01, 1.0, 100.0]}, data, score="pr_auc")

    assert len(results) == 3
    assert sorted(results["C"]) == [0.01, 1.0, 100.0]
    assert results["pr_auc"].is_monotonic_decreasing
    assert (results["fit_seconds"] >= 0).all()
    # Each row matches evaluating that model directly.
    best = fit_logistic({"C": results.loc[0, "C"]}, data)
    expected = evaluate_model(best, data.X_val, data.y_val).summary()
    assert results.loc[0, "pr_auc"] == pytest.approx(expected["pr_auc"])


def test_grid_search_works_with_integer_encoded_xgboost(data_dir: Path) -> None:
    data = load_task("family", data_dir=data_dir)

    def fit_xgboost(params: dict, data: TaskData) -> XGBClassifier:
        return XGBClassifier(n_estimators=5, **params).fit(data.X_train, data.encode(data.y_train))

    results = grid_search(fit_xgboost, {"max_depth": [2, 3]}, data, score="macro_f1")
    assert len(results) == 2


def test_grid_search_records_early_stopping(data_dir: Path) -> None:
    data = load_task("binary", data_dir=data_dir)

    def fit(params: dict, data: TaskData) -> LogisticRegression:
        model = LogisticRegression(Adam(params["lr"]), class_weight="balanced")
        model.fit(
            data.X_train,
            data.y_train,
            epochs=params["epochs"],
            batch_size=64,
            validation_data=(data.X_val, data.y_val),
            patience=3,
        )
        return model

    results = grid_search(fit, {"lr": [1e-2], "epochs": [2, 200]}, data, score="pr_auc")

    assert (results["best_epoch"] <= results["epochs_run"]).all()
    assert (results["epochs_run"] <= results["epochs"]).all()
    capped = results.loc[results["epochs"] == 2].iloc[0]
    assert capped["epochs_run"] == 2
    # scikit-learn models have no early stopping, so no such columns.
    plain = grid_search(fit_logistic, {"C": [1.0]}, data, score="pr_auc")
    assert "best_epoch" not in plain.columns


def test_grid_search_rejects_unknown_score(data_dir: Path) -> None:
    data = load_task("binary", data_dir=data_dir)
    with pytest.raises(KeyError, match="Unknown score"):
        grid_search(fit_logistic, {"C": [1.0]}, data, score="auc")


def test_save_and_load_results(data_dir: Path, tmp_path: Path) -> None:
    data = load_task("family", data_dir=data_dir)
    evaluation = evaluate_model(fit_logistic({}, data), data.X_val, data.y_val)

    path = save_results(
        "family/logistic_val",
        evaluation,
        results_dir=tmp_path / "results",
        params={"C": 1.0},
        seed=np.int64(42),
    )
    record = load_results("family/logistic_val", results_dir=tmp_path / "results")

    assert path == tmp_path / "results/family/logistic_val.json"
    assert record["summary"] == pytest.approx(evaluation.summary())
    assert record["metadata"] == {"params": {"C": 1.0}, "seed": 42}
    assert record["classes"] == ["BENIGN", "DoS", "PortScan"]
    assert record["confusion"] == evaluation.confusion.tolist()
    assert [row["class"] for row in record["per_class"]] == record["classes"]


def test_latex_escape() -> None:
    assert latex_escape("Init_Win_bytes_forward") == r"Init\_Win\_bytes\_forward"
    assert latex_escape("Flow Bytes/s") == "Flow Bytes/s"
    assert latex_escape("50% & #1 $") == r"50\% \& \#1 \$"
    assert latex_escape(r"$\lambda$_x") == r"\$\lambda\$\_x"


def test_timer_measures_elapsed_time() -> None:
    with timer() as t:
        sum(range(1000))
    assert 0 <= t["seconds"] < 1


def test_save_figure_writes_pdf(tmp_path: Path) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    path = save_figure(fig, "test/line", figures_dir=tmp_path)
    plt.close(fig)

    assert path == tmp_path / "test/line.pdf"
    assert path.read_bytes().startswith(b"%PDF")
