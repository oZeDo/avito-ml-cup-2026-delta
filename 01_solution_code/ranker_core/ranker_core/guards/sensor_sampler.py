"""Canonical donor-feed sampler preventing exposure sign flips and own-user future leakage."""

from __future__ import annotations

from typing import Mapping, Optional, Union

import numpy as np


class CanonicalSensorSampler:
    """Enforces randomized-donor selection, own-user exclusion, and strict causal windows.

    Prevents the two most expensive feature-engineering bugs in Avito ranking:
      1. Including ordered train feeds in future-click sensors (caused ``symcand`` sign flip).
      2. Including a user's own later feeds as donors (caused RankerV4 ``hxf*`` leakage).
    """

    def __init__(
        self,
        train_randomized_only: bool = True,
        exclude_own_user: bool = True,
        max_horizon_sec: Optional[float] = None,
        target_feeds_per_day: Optional[Union[int, Mapping[int, int]]] = None,
    ) -> None:
        if max_horizon_sec is not None and float(max_horizon_sec) <= 0.0:
            raise ValueError(f"max_horizon_sec must be > 0 or None, got {max_horizon_sec}")
        if isinstance(target_feeds_per_day, int) and target_feeds_per_day < 1:
            raise ValueError(f"target_feeds_per_day int must be >= 1, got {target_feeds_per_day}")
        self.train_randomized_only = bool(train_randomized_only)
        self.exclude_own_user = bool(exclude_own_user)
        self.max_horizon_sec = float(max_horizon_sec) if max_horizon_sec is not None else None
        self.target_feeds_per_day = target_feeds_per_day

    def select_donor_feeds(
        self,
        feed_days: np.ndarray,
        rf_mask: np.ndarray,
        user_ids: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> np.ndarray:
        """Select donor feed indices enforcing ``& rf_mask`` (when enabled) and per-day stratification.

        Args:
            feed_days: 1D int array of feed day indices of length ``F``.
            rf_mask: 1D boolean array of randomized-feed flags of length ``F``.
            user_ids: Optional 1D int array of user IDs of length ``F`` (validated for shape).
            seed: Deterministic RNG seed for stratified per-day subsampling.

        Returns:
            Sorted 1D ``np.int64`` array of selected donor feed indices.
        """
        days = np.asarray(feed_days, dtype=np.int64)
        rf = np.asarray(rf_mask, dtype=bool)
        if days.ndim != 1 or rf.ndim != 1 or days.shape != rf.shape:
            raise ValueError(
                f"feed_days {days.shape} and rf_mask {rf.shape} must be matching 1D arrays"
            )
        if user_ids is not None:
            uids = np.asarray(user_ids, dtype=np.int64)
            if uids.shape != days.shape:
                raise ValueError(f"user_ids shape {uids.shape} != feed_days shape {days.shape}")

        eligible = rf.copy() if self.train_randomized_only else np.ones(len(days), dtype=bool)
        elig_idx = np.flatnonzero(eligible)
        if self.target_feeds_per_day is None or elig_idx.size == 0:
            return elig_idx.astype(np.int64, copy=False)

        rng = np.random.default_rng(int(seed))
        selected_parts = []
        unique_days = np.unique(days[elig_idx])
        for d in unique_days:
            d_int = int(d)
            day_idx = elig_idx[days[elig_idx] == d_int]
            if isinstance(self.target_feeds_per_day, Mapping):
                if d_int not in self.target_feeds_per_day:
                    continue
                cap = int(self.target_feeds_per_day[d_int])
            else:
                cap = int(self.target_feeds_per_day)
            if cap <= 0:
                continue
            if day_idx.size <= cap:
                selected_parts.append(day_idx)
            else:
                chosen = rng.choice(day_idx, size=cap, replace=False)
                selected_parts.append(chosen)

        if not selected_parts:
            return np.empty(0, dtype=np.int64)
        return np.sort(np.concatenate(selected_parts).astype(np.int64, copy=False))

    def filter_valid_donors(
        self,
        target_user_id: int,
        target_ts: float,
        donor_user_ids: np.ndarray,
        donor_ts: np.ndarray,
        direction: str = "future",
    ) -> np.ndarray:
        """Return boolean mask over donors enforcing own-user exclusion and causal time window.

        Args:
            target_user_id: Target feed ``user_id`` (``0`` = anonymous user, not excluded).
            target_ts: Target feed timestamp (seconds).
            donor_user_ids: 1D int array of donor ``user_id`` values.
            donor_ts: 1D numeric array of donor timestamps (seconds).
            direction: ``"future"`` enforces ``(t, t + H]``; ``"past"`` enforces ``[t - H, t)``.

        Returns:
            1D boolean ``np.ndarray`` of valid donor flags.
        """
        if direction not in ("future", "past"):
            raise ValueError(f"direction must be 'future' or 'past', got {direction!r}")

        du = np.asarray(donor_user_ids, dtype=np.int64)
        dt = np.asarray(donor_ts, dtype=np.float64)
        if du.ndim != 1 or dt.ndim != 1 or du.shape != dt.shape:
            raise ValueError(
                f"donor_user_ids {du.shape} and donor_ts {dt.shape} must be matching 1D arrays"
            )

        t0 = float(target_ts)
        if direction == "future":
            valid = dt > t0
            if self.max_horizon_sec is not None:
                valid &= dt <= (t0 + self.max_horizon_sec)
        else:
            valid = dt < t0
            if self.max_horizon_sec is not None:
                valid &= dt >= (t0 - self.max_horizon_sec)

        t_uid = int(target_user_id)
        if self.exclude_own_user and t_uid != 0:
            valid &= du != t_uid

        return valid


__all__ = [
    "CanonicalSensorSampler",
]
