"""Deterministic stratified train/validation/test splitting."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


@dataclass
class PartitionReport:
    """Size and class distribution of a single partition."""

    rows: int
    fraction: float
    label_counts: dict[str, int]


@dataclass
class SplitReport:
    """Summary of a split run, intended to be saved and cited in the report."""

    seed: int
    train_size: float
    val_size: float
    test_size: float
    target_column: str
    input_rows: int
    partitions: dict[str, PartitionReport] = field(default_factory=dict)
    # Provenance, filled in by the caller since it depends on the environment.
    git_commit: str = ""
    package_versions: dict[str, str] = field(default_factory=dict)

    def to_json(self, path: Path) -> None:
        """Write the report as pretty-printed JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")


def split(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    target_column: str = "Label",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return stratified train, validation, and test partitions."""
    train, val, test, _ = split_with_report(
        df, train_size, val_size, test_size, seed, target_column
    )
    return train, val, test


def split_with_report(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    target_column: str = "Label",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitReport]:
    """
    Create deterministic stratified train, validation, and test partitions.

    Stratification uses the supplied target column. The default is the original
    fine-grained CICIDS2017 Label column. The index must be unique; it is kept
    in each partition so rows can be traced back to the input.

    Returns:
        Tuple containing train, validation, and test DataFrames, and a report.
    """
    sizes = (train_size, val_size, test_size)

    if any(size <= 0 or size >= 1 for size in sizes):
        raise ValueError("All split sizes must be between 0 and 1")
    if not abs(sum(sizes) - 1) < 1e-9:
        raise ValueError("All split sizes summed must total to 1")
    if not df.index.is_unique:
        raise ValueError("DataFrame index must be unique")

    logger.info(
        "Splitting the data with seed %d and size (%f, %f, %f)",
        seed,
        train_size,
        val_size,
        test_size,
    )

    # Split on the index rather than the DataFrame itself, then select rows with
    # .loc. This keeps the results typed as DataFrames (sklearn's stubs type the
    # return value of train_test_split as a list).

    # First reserve the test partition
    train_val_idx, test_idx = train_test_split(
        df.index,
        test_size=test_size,
        random_state=seed,
        stratify=df[target_column],
    )
    train_val = df.loc[train_val_idx]
    test = df.loc[test_idx]

    # Split the remaining data into train and validation
    relative_val_size = val_size / (train_size + val_size)

    train_idx, val_idx = train_test_split(
        train_val.index,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_val[target_column],
    )
    train = train_val.loc[train_idx]
    val = train_val.loc[val_idx]

    report = SplitReport(
        seed=seed,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        target_column=target_column,
        input_rows=len(df),
    )
    for name, part in (("train", train), ("val", val), ("test", test)):
        partition = PartitionReport(
            rows=len(part),
            fraction=round(len(part) / len(df), 6),
            label_counts={str(k): int(v) for k, v in part[target_column].value_counts().items()},
        )
        report.partitions[name] = partition
        logger.info(
            "%s: %d rows (%.2f%%)\n%s",
            name,
            partition.rows,
            100 * partition.fraction,
            part[target_column].value_counts().to_string(),
        )

    return train.copy(), val.copy(), test.copy(), report


def _subsample_fraction(
    counts: pd.Series, n_rows: int, keep_all_below: int
) -> tuple[pd.Index, float]:
    """Classes that ``tuning_subsample`` samples from, and the fraction of each it keeps.

    The fraction is at least 1 when the budget covers every row.
    """
    small = counts[counts < keep_all_below]
    large = counts[counts >= keep_all_below]
    budget = n_rows - int(small.sum())
    if budget <= 0:
        raise ValueError(
            f"n_rows ({n_rows}) must exceed the {int(small.sum())} rows of the classes "
            f"below keep_all_below ({keep_all_below})"
        )
    return large.index, budget / max(int(large.sum()), 1)


def tuning_weights(
    df: pd.DataFrame,
    n_rows: int = 200_000,
    keep_all_below: int = 10_000,
    target_column: str = "Label",
) -> pd.Series:
    """
    Sample weights that give the training partition the class mix of the tuning subsample.

    ``tuning_subsample`` keeps every row of the small classes but only a fraction of the
    large ones, so the small classes make up a larger share of the subsample than of the
    partition. Without class weights, a model tuned on the subsample therefore weights the
    small classes more than the same model trained on the partition. Weighting each row
    by the probability that ``tuning_subsample`` keeps it, scaled to average one, makes
    the weighted loss on the partition equal in expectation to the unweighted loss on the
    subsample, so the tuned hyperparameters keep their meaning. Since the losses divide
    by the number of samples, see ``nn.losses``, the loss also stays on the same scale.

    LLM-assisted
    ------------
    Tool: Claude (claude-opus-5-5, Claude Code CLI, December 2026)
    Role: Wrote the function after the author found that the unweighted models did worse
        on the small classes when trained on the full partition.

    Returns:
        The weight of each row, with the index of ``df``.
    """
    large, fraction = _subsample_fraction(df[target_column].value_counts(), n_rows, keep_all_below)
    kept = df[target_column].isin(large).map({True: min(fraction, 1.0), False: 1.0})
    weights = kept.astype(float) / kept.astype(float).mean()
    return weights.rename("weight")


def tuning_subsample(
    df: pd.DataFrame,
    n_rows: int = 200_000,
    keep_all_below: int = 10_000,
    seed: int = 42,
    target_column: str = "Label",
) -> pd.DataFrame:
    """
    Draw a subsample of the training partition for hyperparameter tuning.

    Every class with fewer than ``keep_all_below`` rows is kept in full, so the
    minority classes are as well represented as in the full partition. The remaining
    budget of ``n_rows`` is spread over the larger classes in proportion to their
    sizes, by sampling the same fraction of each. The minority classes therefore make
    up a larger share of the subsample than of the partition; balanced class weights,
    computed on the subsample, make the weighted loss insensitive to this.

    The index is kept, so the rows can be traced back to the partition.

    LLM-assisted
    ------------
    Tool: Claude (claude-opus-5-5, Claude Code CLI, December 2026)
    Role: Wrote the function from the tuning protocol discussed with the author.

    Returns:
        The subsample, with the rows in the order of ``df``.
    """
    large, fraction = _subsample_fraction(df[target_column].value_counts(), n_rows, keep_all_below)
    if fraction >= 1:
        logger.info("Tuning subsample covers the whole partition (%d rows)", len(df))
        return df.copy()

    is_large = df[target_column].isin(large)
    sampled = (
        df.loc[is_large]
        .groupby(target_column, group_keys=False, observed=True)
        .sample(frac=fraction, random_state=seed)
    )
    keep = ~is_large | df.index.isin(sampled.index)
    subsample = df.loc[keep]

    logger.info(
        "Tuning subsample: %d of %d rows (%.1f%% of each class with >= %d rows)\n%s",
        len(subsample),
        len(df),
        100 * fraction,
        keep_all_below,
        subsample[target_column].value_counts().to_string(),
    )
    return subsample.copy()
