import numpy as np
import pandas as pd
import pytest

from fys_stk4155_p3.data.preprocess import (
    DROP_COLUMNS,
    FLAG_COLUMNS,
    SENTINEL_COLUMNS,
    Preprocessor,
    missing_indicator_name,
)

LOG_COLUMNS = ["Flow Duration", "Flow Bytes/s"]


def make_features(n: int = 6, seed: int = 0) -> pd.DataFrame:
    """Small cleaned-like feature matrix with one or more columns from each group."""
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {
        "Flow Duration": rng.integers(1, 10**8, n).astype(np.int32),
        "Flow Bytes/s": rng.uniform(0, 1e9, n).astype(np.float32),
        "Init_Win_bytes_forward": np.array([-1, 0, 255, 8192, -1, 65535][:n], dtype=np.int32),
        "Init_Win_bytes_backward": np.array([-1, -1, 0, 229, 29200, 65535][:n], dtype=np.int32),
        "min_seg_size_forward": rng.choice([20, 32, 40], n).astype(np.int32),
        "Destination Port": rng.choice([53, 80, 443], n).astype(np.int32),
        "Avg Fwd Segment Size": rng.uniform(0, 100, n).astype(np.float32),
    }
    for flag in FLAG_COLUMNS:
        data[flag] = rng.integers(0, 2, n).astype(np.int32)
    index = pd.Index(rng.permutation(1000)[:n], name="row_id")
    return pd.DataFrame(data, index=index)


@pytest.fixture
def train() -> pd.DataFrame:
    return make_features(seed=0)


@pytest.fixture
def val() -> pd.DataFrame:
    return make_features(seed=1)


def test_output_columns(train: pd.DataFrame) -> None:
    Z = Preprocessor().fit_transform(train)

    expected = {
        *LOG_COLUMNS,
        *SENTINEL_COLUMNS,
        "min_seg_size_forward",
        *FLAG_COLUMNS,
        *(missing_indicator_name(c) for c in SENTINEL_COLUMNS),
    }
    assert set(Z.columns) == expected
    assert not set(DROP_COLUMNS) & set(Z.columns)
    assert "Destination Port" not in Z.columns


def test_float64_and_index_kept(train: pd.DataFrame) -> None:
    Z = Preprocessor().fit_transform(train)

    assert (Z.dtypes == np.float64).all()
    assert Z.index.equals(train.index)
    assert np.isfinite(Z.to_numpy()).all()


def test_scaled_columns_are_standardised_on_train(train: pd.DataFrame) -> None:
    p = Preprocessor().fit(train)
    Z = p.transform(train)[p.mean_.index]

    np.testing.assert_allclose(Z.mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(Z.std(ddof=0), 1.0)


def test_log_transform_then_standardise(train: pd.DataFrame) -> None:
    Z = Preprocessor().fit_transform(train)

    for column in LOG_COLUMNS:
        logged = np.log1p(train[column].to_numpy(dtype=np.float64))
        expected = (logged - logged.mean()) / logged.std()
        np.testing.assert_allclose(Z[column].to_numpy(), expected)


def test_scale_only_column_is_not_logged(train: pd.DataFrame) -> None:
    Z = Preprocessor().fit_transform(train)

    raw = train["min_seg_size_forward"].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(Z["min_seg_size_forward"], (raw - raw.mean()) / raw.std())


def test_sentinel_gets_indicator_and_is_treated_as_zero(train: pd.DataFrame) -> None:
    Z = Preprocessor().fit_transform(train)

    for column in SENTINEL_COLUMNS:
        is_sentinel = train[column] == -1
        indicator = Z[missing_indicator_name(column)]
        assert indicator.tolist() == is_sentinel.astype(float).tolist()

        logged = np.log1p(train[column].clip(lower=0).to_numpy(dtype=np.float64))
        expected = (logged - logged.mean()) / logged.std()
        np.testing.assert_allclose(Z[column].to_numpy(), expected)


def test_flags_pass_through_unchanged(train: pd.DataFrame) -> None:
    Z = Preprocessor().fit_transform(train)

    for flag in FLAG_COLUMNS:
        assert Z[flag].tolist() == train[flag].astype(float).tolist()


def test_transform_uses_training_statistics_only(train: pd.DataFrame, val: pd.DataFrame) -> None:
    p = Preprocessor().fit(train)
    Z_val = p.transform(val)

    logged_train = np.log1p(train["Flow Duration"].to_numpy(dtype=np.float64))
    logged_val = np.log1p(val["Flow Duration"].to_numpy(dtype=np.float64))
    expected = (logged_val - logged_train.mean()) / logged_train.std()
    np.testing.assert_allclose(Z_val["Flow Duration"].to_numpy(), expected)

    # Transforming other data must not change the fitted statistics.
    assert p.transform(train).equals(Preprocessor().fit_transform(train))


def test_constant_column_is_centred_not_divided_by_zero(train: pd.DataFrame) -> None:
    train = train.assign(**{"Flow Bytes/s": np.float32(5.0)})
    Z = Preprocessor().fit_transform(train)

    # Without the guard, dividing the rounding noise in the std gives values of order 1.
    np.testing.assert_allclose(Z["Flow Bytes/s"], 0.0, atol=1e-12)


def test_rejects_negative_values_in_log_columns(train: pd.DataFrame) -> None:
    train.loc[train.index[0], "Flow Duration"] = -3

    with pytest.raises(ValueError, match="Flow Duration"):
        Preprocessor().fit(train)


def test_rejects_missing_required_columns(train: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="min_seg_size_forward"):
        Preprocessor().fit(train.drop(columns="min_seg_size_forward"))


def test_transform_before_fit_raises(train: pd.DataFrame) -> None:
    with pytest.raises(RuntimeError, match="fitted"):
        Preprocessor().transform(train)
