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
        minority classes are detected. The weighted F1 score instead weights each class by
        its support, as Sharafaldin et al. (2018) and Maseer et al. (2021) report it; it is
        dominated by the benign class and is included only for comparison with them.
        Classes absent from the partition are left out of
        the macro PR-AUC, since their PR-AUC is undefined. The binary task adds the
        metrics of the attack class and the false positive rate, the fraction of benign
        flows flagged as attacks, which decides the number of false alarms.
        """
        summary = {
            "accuracy": self.accuracy,
            "balanced_accuracy": float(np.mean(self.recall)),
            "macro_f1": float(np.mean(self.f1)),
            "weighted_f1": float(np.average(self.f1, weights=self.support)),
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
    indices = pd.Index(classes).get_indexer(pd.Index(y_true))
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


def best_f1_threshold(y_true: ArrayLike, scores: ArrayLike) -> float:
    """Decision threshold that maximises the F1 score of the positive class.

    Choose it on the validation partition and pass it to ``evaluate`` for the test
    partition. Every distinct score is a candidate cut, predicting positive for the
    samples scoring at least as high; the F1 score of all cuts follows from cumulative
    counts after one sort. Since ``evaluate`` predicts positive for scores strictly above
    the threshold, the returned threshold lies halfway between the best cut and the next
    lower score, which reproduces the cut exactly on these scores and leaves a margin on
    either side for new data. Ties in F1 go to the higher threshold, with fewer false
    alarms.

    Args:
        y_true: True binary labels, 1 (or True) for the positive class, shape (n_samples,).
        scores: Predicted probability of the positive class, shape (n_samples,), such as
            ``model.predict_proba(X)[:, 1]``.

    Returns:
        The threshold, in [0, 1] for scores in [0, 1].

    Raises:
        ValueError: If the shapes disagree, the labels are not binary, or there are no
            positive samples.
    """
    y = np.asarray(y_true).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != scores.shape or y.size == 0:
        raise ValueError(
            f"y_true and scores must be non-empty with equal shapes, got {y.shape} and "
            f"{scores.shape}."
        )
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")
    positive = y.astype(bool)
    n_positive = int(positive.sum())
    if n_positive == 0:
        raise ValueError("y_true has no positive samples, so F1 is undefined.")

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    true_positives = np.cumsum(positive[order])
    false_positives = np.cumsum(~positive[order])
    # Last position of each distinct score: a cut there includes all its ties.
    cuts = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    f1 = 2 * true_positives[cuts] / (true_positives[cuts] + false_positives[cuts] + n_positive)

    best = cuts[np.argmax(f1)]
    cut = sorted_scores[best]
    if best + 1 == len(scores):
        # Everything is predicted positive: go just below the lowest score.
        return float(max(np.nextafter(cut, -np.inf), 0.0))
    next_lower = sorted_scores[best + 1]
    midpoint = (cut + next_lower) / 2
    # For adjacent floating-point numbers the midpoint may round up to the cut itself.
    return float(midpoint if midpoint < cut else next_lower)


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
