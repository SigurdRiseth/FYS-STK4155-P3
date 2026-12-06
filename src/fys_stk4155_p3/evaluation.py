"""Shared evaluation of the classifiers on a validation or test partition.

Every model (logistic regression, the FFNN, the random forest and XGBoost) exposes
``predict_proba`` and ``classes_``, so all of them are evaluated by the same function
from their predicted class probabilities. The threshold-free metric is the area under
the precision-recall curve (PR-AUC, computed as the average precision), which is
informative under heavy class imbalance, unlike accuracy or ROC-AUC. The other metrics
are computed from the hard predictions, so they depend on the decision threshold in the
binary task.

The confusion matrix, precision, recall and F1 score come from ``metrics``; the
average precision and ROC-AUC come from Scikit-Learn.

LLM-assisted
------------
Tool: Claude (claude-opus-5-5, Claude Code CLI, December 2026)
Role: Wrote the module from the evaluation plan discussed with the author.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

from fys_stk4155_p3.metrics import confusion_matrix, f1_score, precision_score, recall_score


class ProbabilisticClassifier(Protocol):
    """Any fitted classifier with class probabilities, such as the Scikit-Learn ones."""

    classes_: NDArray | None

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]: ...


@dataclass(frozen=True)
class Evaluation:
    """Metrics of one model on one partition.

    The per-class arrays are in the order of ``classes``. In the binary task the second
    class is the positive one (the attack class, since ``is_attack`` is 1 for attacks),
    and ``threshold`` is the probability above which a sample is predicted positive.
    """

    classes: list[str]
    confusion: NDArray[np.int_]
    precision: NDArray[np.float64]
    recall: NDArray[np.float64]
    f1: NDArray[np.float64]
    average_precision: NDArray[np.float64]
    roc_auc: float | None = None
    threshold: float | None = None

    @property
    def support(self) -> NDArray[np.int_]:
        """Number of true samples of each class."""
        return self.confusion.sum(axis=1)

    @property
    def accuracy(self) -> float:
        return float(np.trace(self.confusion) / self.confusion.sum())

    def per_class(self) -> pd.DataFrame:
        """Table with the support, precision, recall, F1 score and PR-AUC of each class."""
        return pd.DataFrame(
            {
                "support": self.support,
                "precision": self.precision,
                "recall": self.recall,
                "f1": self.f1,
                "pr_auc": self.average_precision,
            },
            index=pd.Index(self.classes, name="class"),
        )

    def summary(self) -> dict[str, float]:
        """Headline metrics, for comparing models in a single table.

        Macro averages weight every class equally, so they are dominated by how well the
        minority classes are detected. Classes absent from the partition are left out of
        the macro PR-AUC, since their PR-AUC is undefined. The binary task adds the
        metrics of the attack class and the false positive rate, the fraction of benign
        flows flagged as attacks, which decides the number of false alarms.
        """
        summary = {
            "accuracy": self.accuracy,
            "balanced_accuracy": float(np.mean(self.recall)),
            "macro_f1": float(np.mean(self.f1)),
            "macro_pr_auc": float(np.nanmean(self.average_precision)),
        }
        if len(self.classes) == 2:
            benign_total = self.support[0]
            summary |= {
                "precision": float(self.precision[1]),
                "recall": float(self.recall[1]),
                "f1": float(self.f1[1]),
                "pr_auc": float(self.average_precision[1]),
                "roc_auc": float("nan") if self.roc_auc is None else self.roc_auc,
                "false_positive_rate": float(self.confusion[0, 1] / benign_total)
                if benign_total
                else float("nan"),
            }
        return summary


def evaluate(
    y_true: ArrayLike,
    proba: ArrayLike,
    classes: Sequence | NDArray,
    threshold: float | None = None,
) -> Evaluation:
    """Evaluate predicted class probabilities against the true labels.

    Args:
        y_true: True class labels, shape (n_samples,), each one of ``classes``.
        proba: Predicted probability of each class, shape (n_samples, n_classes), with
            the columns in the order of ``classes`` (as ``predict_proba`` returns them).
        classes: The class labels, in the column order of ``proba``.
        threshold: Binary task only: predict the second class when its probability
            exceeds this. Defaults to 0.5. Multiclass predictions are the most probable
            class.

    Returns:
        The evaluation.

    Raises:
        ValueError: If the shapes disagree, ``y_true`` has labels not in ``classes``, or
            a threshold is given for more than two classes.
    """
    classes = list(classes)
    n_classes = len(classes)
    proba = np.asarray(proba, dtype=np.float64)
    y_true = np.asarray(y_true).ravel()

    if n_classes < 2:
        raise ValueError(f"Need at least two classes, got {n_classes}.")
    if proba.shape != (len(y_true), n_classes):
        raise ValueError(f"proba must have shape ({len(y_true)}, {n_classes}), got {proba.shape}.")
    indices = pd.Index(classes).get_indexer(y_true)
    if (indices < 0).any():
        unknown = sorted({str(label) for label in y_true[indices < 0]})
        raise ValueError(f"y_true has labels not in classes: {unknown}.")

    if n_classes == 2:
        threshold = 0.5 if threshold is None else threshold
        if not 0 <= threshold <= 1:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}.")
        predicted = (proba[:, 1] > threshold).astype(np.int_)
    elif threshold is not None:
        raise ValueError("threshold is only defined for two classes.")
    else:
        predicted = np.argmax(proba, axis=1)

    one_hot = np.eye(n_classes, dtype=np.int_)[indices]
    average_precision = np.array(
        [
            average_precision_score(one_hot[:, k], proba[:, k]) if one_hot[:, k].any() else np.nan
            for k in range(n_classes)
        ]
    )
    roc_auc = None
    if n_classes == 2 and 0 < indices.sum() < len(indices):
        roc_auc = float(roc_auc_score(indices, proba[:, 1]))

    return Evaluation(
        classes=[str(c) for c in classes],
        confusion=confusion_matrix(indices, predicted, n_classes),
        precision=precision_score(indices, predicted, n_classes),
        recall=recall_score(indices, predicted, n_classes),
        f1=f1_score(indices, predicted, n_classes),
        average_precision=average_precision,
        roc_auc=roc_auc,
        threshold=threshold,
    )


def evaluate_model(
    model: ProbabilisticClassifier,
    X: NDArray[np.float64],
    y_true: ArrayLike,
    threshold: float | None = None,
    classes: Sequence | NDArray | None = None,
) -> Evaluation:
    """Evaluate a fitted classifier on (X, y_true), see ``evaluate``.

    Args:
        model: Fitted classifier with ``predict_proba`` and ``classes_``.
        X: Input data, shape (n_samples, n_features).
        y_true: True class labels, shape (n_samples,).
        threshold: Decision threshold for the binary task, see ``evaluate``.
        classes: Labels of the columns of ``predict_proba``, if they differ from
            ``model.classes_``; for example the class names when XGBoost was trained
            on integer-encoded labels.

    Returns:
        The evaluation.
    """
    if classes is None:
        if model.classes_ is None:
            raise RuntimeError("The model must be fitted before evaluation.")
        classes = model.classes_
    return evaluate(y_true, model.predict_proba(X), classes, threshold)
