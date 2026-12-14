import pandas as pd
import pytest

from fys_stk4155_p3.data.split import split, split_with_report, tuning_subsample, tuning_weights


@pytest.fixture
def df() -> pd.DataFrame:
    """Imbalanced frame with a non-contiguous index, as left behind by cleaning."""
    labels = ["BENIGN"] * 800 + ["DoS"] * 180 + ["Rare"] * 20
    return pd.DataFrame(
        {"x": range(len(labels)), "Label": labels},
        index=pd.RangeIndex(0, 2 * len(labels), 2, name="row_id"),
    )


def test_partitions_are_disjoint_and_complete(df: pd.DataFrame) -> None:
    train, val, test = split(df)

    assert (len(train), len(val), len(test)) == (700, 150, 150)
    assert sorted([*train.index, *val.index, *test.index]) == list(df.index)
    assert train.index.name == "row_id"


def test_stratifies_on_label(df: pd.DataFrame) -> None:
    _, _, test = split(df)

    assert test["Label"].value_counts().to_dict() == {"BENIGN": 120, "DoS": 27, "Rare": 3}


def test_is_deterministic(df: pd.DataFrame) -> None:
    first, second = split(df), split(df)
    other_seed = split(df, seed=0)

    for a, b in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(a, b)
    assert not first[2].index.equals(other_seed[2].index)


def test_report_matches_partitions(df: pd.DataFrame) -> None:
    train, _, test, report = split_with_report(df)

    assert report.input_rows == len(df)
    assert report.partitions["train"].rows == len(train)
    assert report.partitions["test"].label_counts == test["Label"].value_counts().to_dict()


@pytest.mark.parametrize(
    "sizes",
    [(0.7, 0.2, 0.2), (1.0, 0.0, 0.0), (0.8, -0.1, 0.3)],
)
def test_rejects_invalid_sizes(df: pd.DataFrame, sizes: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError, match="split sizes"):
        split(df, *sizes)


def test_rejects_duplicate_index(df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="unique"):
        split(pd.concat([df, df]))


def test_tuning_subsample_keeps_small_classes_and_samples_large_ones(df: pd.DataFrame) -> None:
    # Rare (20) is kept in full; the 80 remaining rows are 80/980 = 8.2% of BENIGN
    # (800 -> 65) and of DoS (180 -> 15).
    sub = tuning_subsample(df, n_rows=100, keep_all_below=50)

    assert sub["Label"].value_counts().to_dict() == {"BENIGN": 65, "Rare": 20, "DoS": 15}
    assert set(sub.index) <= set(df.index)
    assert sub.index.name == "row_id"
    assert sub.index.is_monotonic_increasing  # rows stay in the order of df
    pd.testing.assert_frame_equal(sub, df.loc[sub.index])


def test_tuning_subsample_is_deterministic(df: pd.DataFrame) -> None:
    first = tuning_subsample(df, n_rows=100, keep_all_below=50)
    second = tuning_subsample(df, n_rows=100, keep_all_below=50)
    other_seed = tuning_subsample(df, n_rows=100, keep_all_below=50, seed=0)

    pd.testing.assert_frame_equal(first, second)
    assert not first.index.equals(other_seed.index)


def test_tuning_subsample_larger_than_partition_returns_everything(df: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(tuning_subsample(df, n_rows=5000), df)


def test_tuning_subsample_rejects_budget_below_small_classes(df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="must exceed"):
        tuning_subsample(df, n_rows=10, keep_all_below=50)


def test_tuning_weights_reproduce_the_class_mix_of_the_subsample(df: pd.DataFrame) -> None:
    weights = tuning_weights(df, n_rows=100, keep_all_below=50)

    assert weights.index.equals(df.index)
    assert weights.mean() == pytest.approx(1.0)
    # Weighted class shares of the partition equal the expected shares of the subsample:
    # Rare 20 of 100, and the 80 sampled rows split 800:180 between BENIGN and DoS.
    shares = weights.groupby(df["Label"]).sum() / weights.sum()
    assert shares["Rare"] == pytest.approx(0.2)
    assert shares["BENIGN"] == pytest.approx(0.8 * 800 / 980)
    assert shares["DoS"] == pytest.approx(0.8 * 180 / 980)


def test_tuning_weights_are_one_when_the_subsample_covers_everything(df: pd.DataFrame) -> None:
    assert (tuning_weights(df, n_rows=5000) == 1.0).all()
