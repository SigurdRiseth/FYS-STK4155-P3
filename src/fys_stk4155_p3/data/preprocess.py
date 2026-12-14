"""Feature preprocessing for CICIDS2017, fitted on the training split only.

The cleaned features fall into these groups, each handled differently:

- ``Destination Port`` is dropped. It is a categorical identifier rather than a
  measurement, and in the testbed it acts as a shortcut: most attack flows target
  port 80, and every Infiltration and Heartbleed flow in the training split targets
  port 444.
- Redundant features are dropped. They are identical, or nearly so, to another
  feature in the training split, so they slip through ``drop_duplicate_columns``,
  which runs on the full data before rows are removed.
- Heavy-tailed, non-negative counts, sizes, durations and rates are transformed with
  log(1 + x), then standardised.
- ``Init_Win_bytes_*`` use -1 as a sentinel for "not observed". Each gets a binary
  missing indicator; the sentinel is then set to 0 before the log transform, so the
  scaler does not mistake it for a small window size.
- ``min_seg_size_forward`` takes few distinct values and is not skewed, so it is only
  standardised.
- Binary TCP flags are passed through unchanged.

The means and standard deviations come from the data passed to ``fit``, so fit on the
training split and only ``transform`` the validation and test splits. The output is
float64.

LLM-assisted
------------
Tool: Claude (claude-opus-5-5, Claude Code CLI, December 2026)
Role: Wrote the module from the preprocessing plan discussed with the author, based on
    the author's exploratory data analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Destination Port is a shortcut feature (see the module docstring). The rest are
# identical or (nearly) identical to another feature in the training split:
# Avg * Segment Size == * Packet Length Mean, Subflow * Bytes ~ Total Length of *
# Packets, ECE == RST in all but 2 rows, Variance == Std**2. Fwd URG Flags is 1 in
# only 56 training rows.
DROP_COLUMNS = (
    "Destination Port",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Subflow Fwd Bytes",
    "Subflow Bwd Bytes",
    "ECE Flag Count",
    "Packet Length Variance",
    "Fwd URG Flags",
)

FLAG_COLUMNS = (
    "Fwd PSH Flags",
    "FIN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
)

# -1 means "not observed" (see cleaning.NEGATIVE_ALLOWED_COLUMNS).
SENTINEL_COLUMNS = ("Init_Win_bytes_forward", "Init_Win_bytes_backward")
SENTINEL = -1

SCALE_ONLY_COLUMNS = ("min_seg_size_forward",)


def _log1p(X: pd.DataFrame) -> pd.DataFrame:
    """log(1 + x) in float64, keeping the index and column names."""
    return pd.DataFrame(np.log1p(X.to_numpy(dtype=np.float64)), index=X.index, columns=X.columns)


def missing_indicator_name(column: str) -> str:
    """Name of the missing-value indicator added for a sentinel column."""
    return f"{column} missing"


class Preprocessor:
    """Transform the CICIDS2017 feature matrix for the scale-sensitive models."""

    def fit(self, X: pd.DataFrame) -> Preprocessor:
        """Learn the feature groups and the scaling statistics from X."""
        self._check_columns(X)
        known = {*DROP_COLUMNS, *FLAG_COLUMNS, *SENTINEL_COLUMNS, *SCALE_ONLY_COLUMNS}
        self.log_columns_ = [c for c in X.columns if c not in known]

        negative = [c for c in self.log_columns_ if (X[c] < 0).any()]
        if negative:
            raise ValueError(f"Negative values in log-transformed columns: {negative}")

        scaled = self._scaled_part(X)
        self.mean_ = scaled.mean()
        std = scaled.std(ddof=0)
        # A constant column (possible in a small subsample) is centred but not scaled.
        # Its computed std is rounding noise rather than exactly 0, hence the tolerance.
        self.scale_ = std.where(std > 1e-12, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted transformation. The index of X is kept."""
        if not hasattr(self, "mean_"):
            raise RuntimeError("Preprocessor must be fitted before transform")
        self._check_columns(X)

        scaled = (self._scaled_part(X) - self.mean_) / self.scale_
        flags = X[list(FLAG_COLUMNS)].astype(np.float64)
        indicators = pd.DataFrame(
            {
                missing_indicator_name(c): (X[c] == SENTINEL).astype(np.float64)
                for c in SENTINEL_COLUMNS
            },
            index=X.index,
        )
        return pd.concat([scaled, flags, indicators], axis=1)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit on X and return X transformed."""
        return self.fit(X).transform(X)

    def _scaled_part(self, X: pd.DataFrame) -> pd.DataFrame:
        """The columns that get standardised, before standardisation."""
        logged = _log1p(X[self.log_columns_])
        sentinels = _log1p(X[list(SENTINEL_COLUMNS)].clip(lower=0))
        scale_only = X[list(SCALE_ONLY_COLUMNS)].astype(np.float64)
        return pd.concat([logged, sentinels, scale_only], axis=1)

    @staticmethod
    def _check_columns(X: pd.DataFrame) -> None:
        required = {*FLAG_COLUMNS, *SENTINEL_COLUMNS, *SCALE_ONLY_COLUMNS}
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
