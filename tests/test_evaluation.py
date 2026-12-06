"""Tests of the shared evaluation, compared with Scikit-Learn.

LLM-assisted
------------
Tool: Claude (claude-opus-5-5, Claude Code CLI, December 2026)
Role: Wrote the tests (project 3).
"""

import numpy as np
import pytest
from numpy.typing import NDArray
from sklearn import metrics as sk_metrics

from fys_stk4155_p3.evaluation import best_f1_threshold, evaluate, evaluate_model

FAMILIES = ["BENIGN", "DoS", "PortScan"]


def random_proba(n: int, n_classes: int, seed: int = 0) -> NDArray[np.float64]:
    """Random rows on the probability simplex."""
    rng = np.random.default_rng(seed)
    proba = rng.random((n, n_classes))
    return proba / proba.sum(axis=1, keepdims=True)


def binary_data(seed: int = 0) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
    """Imbalanced binary labels with informative but noisy probabilities."""
    rng = np.random.default_rng(seed)
    y = (rng.random(500) < 0.2).astype(int)
    p = np.clip(0.3 * y + 0.7 * rng.random(500), 0, 1)
    return y, np.column_stack([1 - p, p])


def test_binary_matches_scikit_learn() -> None:
    y, proba = binary_data()
    result = evaluate(y, proba, classes=[0, 1], threshold=0.6)
    y_pred = (proba[:, 1] > 0.6).astype(int)

    np.testing.assert_array_equal(result.confusion, sk_metrics.confusion_matrix(y, y_pred))
    summary = result.summary()
    assert summary["precision"] == pytest.approx(sk_metrics.precision_score(y, y_pred))
    assert summary["recall"] == pytest.approx(sk_metrics.recall_score(y, y_pred))
    assert summary["f1"] == pytest.approx(sk_metrics.f1_score(y, y_pred))
    assert summary["pr_auc"] == pytest.approx(sk_metrics.average_precision_score(y, proba[:, 1]))
    assert summary["roc_auc"] == pytest.approx(sk_metrics.roc_auc_score(y, proba[:, 1]))
    assert summary["balanced_accuracy"] == pytest.approx(
        sk_metrics.balanced_accuracy_score(y, y_pred)
    )
    false_positives = np.sum((y == 0) & (y_pred == 1))
    assert summary["false_positive_rate"] == pytest.approx(false_positives / np.sum(y == 0))


def test_multiclass_matches_scikit_learn() -> None:
    rng = np.random.default_rng(1)
    y = rng.choice(FAMILIES, 300, p=[0.7, 0.2, 0.1])
    proba = random_proba(300, 3, seed=1)
    result = evaluate(y, proba, classes=FAMILIES)
    y_pred = np.array(FAMILIES)[np.argmax(proba, axis=1)]

    np.testing.assert_array_equal(
        result.confusion, sk_metrics.confusion_matrix(y, y_pred, labels=FAMILIES)
    )
    np.testing.assert_allclose(
        result.f1, sk_metrics.f1_score(y, y_pred, labels=FAMILIES, average=None)
    )
    expected_ap = [
        sk_metrics.average_precision_score(y == c, proba[:, k]) for k, c in enumerate(FAMILIES)
    ]
    np.testing.assert_allclose(result.average_precision, expected_ap)
    summary = result.summary()
    assert summary["macro_f1"] == pytest.approx(sk_metrics.f1_score(y, y_pred, average="macro"))
    assert summary["weighted_f1"] == pytest.approx(
        sk_metrics.f1_score(y, y_pred, average="weighted")
    )
    assert summary["accuracy"] == pytest.approx(sk_metrics.accuracy_score(y, y_pred))
    assert "roc_auc" not in summary
    assert result.threshold is None


def test_perfect_predictions() -> None:
    y = np.array(["DoS", "BENIGN", "PortScan", "BENIGN"])
    proba = np.eye(3)[[1, 0, 2, 0]]
    summary = evaluate(y, proba, classes=FAMILIES).summary()

    assert summary == pytest.approx(
        {
            "accuracy": 1.0,
            "balanced_accuracy": 1.0,
            "macro_f1": 1.0,
            "weighted_f1": 1.0,
            "macro_pr_auc": 1.0,
        }
    )


def test_threshold_moves_binary_predictions() -> None:
    y, proba = binary_data()
    default = evaluate(y, proba, classes=[0, 1])
    strict = evaluate(y, proba, classes=[0, 1], threshold=0.9)

    assert default.threshold == 0.5
    assert strict.confusion[:, 1].sum() < default.confusion[:, 1].sum()
    # PR-AUC does not depend on the threshold.
    np.testing.assert_allclose(strict.average_precision, default.average_precision)


def test_class_absent_from_partition_has_undefined_pr_auc() -> None:
    y = np.array(["BENIGN", "DoS", "BENIGN", "DoS"])
    result = evaluate(y, random_proba(4, 3), classes=FAMILIES)

    assert np.isnan(result.average_precision[2])
    assert result.support[2] == 0
    assert np.isfinite(result.summary()["macro_pr_auc"])


def test_per_class_table() -> None:
    y, proba = binary_data()
    names = np.array(["benign", "attack"])[y]
    table = evaluate(names, proba, classes=["benign", "attack"]).per_class()

    assert table.index.tolist() == ["benign", "attack"]
    assert table.columns.tolist() == ["support", "precision", "recall", "f1", "pr_auc"]
    assert table["support"].tolist() == [int(np.sum(y == 0)), int(np.sum(y == 1))]


class FixedModel:
    """Stand-in for a fitted classifier, returning fixed probabilities."""

    def __init__(self, proba: NDArray[np.float64], classes: NDArray) -> None:
        self.proba = proba
        self.classes_: NDArray | None = classes

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.proba


def test_evaluate_model_uses_model_classes_or_override() -> None:
    proba = random_proba(50, 3, seed=2)
    y = np.random.default_rng(2).choice(FAMILIES, 50)

    expected = evaluate(y, proba, FAMILIES).summary()
    model = FixedModel(proba, np.array(FAMILIES))
    assert evaluate_model(model, np.zeros((50, 1)), y).summary() == expected

    # XGBoost trained on integer-encoded labels: map its columns to the class names.
    encoded = FixedModel(proba, np.arange(3))
    result = evaluate_model(encoded, np.zeros((50, 1)), y, classes=FAMILIES)
    assert result.summary() == expected


def test_invalid_input_raises() -> None:
    y, proba = binary_data()
    with pytest.raises(ValueError, match="shape"):
        evaluate(y, proba[:, :1], classes=[0, 1])
    with pytest.raises(ValueError, match="not in classes"):
        evaluate(y + 1, proba, classes=[0, 1])
    with pytest.raises(ValueError, match="threshold"):
        evaluate(y, proba, classes=[0, 1], threshold=1.5)
    with pytest.raises(ValueError, match="two classes"):
        evaluate(np.array(FAMILIES), np.eye(3), classes=FAMILIES, threshold=0.5)
    with pytest.raises(RuntimeError, match="fitted"):
        evaluate_model(FixedModel(proba, None), np.zeros((500, 1)), y)  # type: ignore[arg-type]


def f1_at(y: NDArray, scores: NDArray[np.float64], threshold: float) -> float:
    """F1 score of the positive class when ``evaluate`` uses this threshold."""
    proba = np.column_stack([1 - scores, scores])
    return evaluate(y, proba, classes=[0, 1], threshold=threshold).summary()["f1"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_threshold_reaches_the_best_f1_on_the_precision_recall_curve(seed: int) -> None:
    y, proba = binary_data(seed)
    scores = np.round(proba[:, 1], 2)  # rounding creates ties
    threshold = best_f1_threshold(y, scores)

    precision, recall, _ = sk_metrics.precision_recall_curve(y, scores)
    with np.errstate(invalid="ignore"):
        best = np.nanmax(2 * precision * recall / (precision + recall))
    assert f1_at(y, scores, threshold) == pytest.approx(best)


def test_threshold_lies_between_the_scores_it_separates() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.3, 0.7, 0.9])

    assert best_f1_threshold(y, scores) == pytest.approx(0.5)
    assert f1_at(y, scores, 0.5) == 1.0


def test_threshold_ties_go_to_fewer_positives() -> None:
    # Cutting at 0.8 (TP 1, FP 0) or at 0.2 (TP 2, FP 2) both give F1 = 2/3.
    y = np.array([1, 0, 0, 1])
    scores = np.array([0.8, 0.6, 0.4, 0.2])

    assert best_f1_threshold(y, scores) == pytest.approx(0.7)


def test_threshold_for_predicting_everything_positive() -> None:
    y = np.array([1, 1, 1, 0])
    scores = np.array([0.3, 0.3, 0.3, 0.3])
    threshold = best_f1_threshold(y, scores)

    assert threshold < 0.3
    assert f1_at(y, scores, threshold) == pytest.approx(6 / 7)


def test_threshold_invalid_input_raises() -> None:
    with pytest.raises(ValueError, match="shapes"):
        best_f1_threshold([0, 1], [0.5])
    with pytest.raises(ValueError, match="only 0 and 1"):
        best_f1_threshold([0, 2], [0.1, 0.9])
    with pytest.raises(ValueError, match="no positive"):
        best_f1_threshold([0, 0], [0.1, 0.9])
