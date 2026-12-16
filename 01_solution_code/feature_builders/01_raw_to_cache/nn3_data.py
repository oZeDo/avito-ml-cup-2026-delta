"""Portable helper module for causal feature builders (`day_off`, `CAUS_DROP`, env-configurable paths)."""
from __future__ import annotations

import os
import numpy as np

W = os.environ.get("AVITO_WORK", "")
CAUS = os.environ.get("AVITO_CAUS", "")
CAUS_EXTRA = [b for b in os.environ.get("CAUS_EXTRA", "").split(",") if b]
CAUS_BLOCKS = ("uk_c", "oc_c", "fs_c", "tm_c") + tuple(CAUS_EXTRA)
TEACHER = os.environ.get("AVITO_TEACHER", "")

CAUS_DROP = {
    "lab_stale_d",
    "tm_vt_n",
    "tm_vt_n1d",
    "tm_vt_n3d",
    "tm_hvt_n",
    "up_dt_any_h",
    "up_it_dt_h",
    "emb_missing",
    "u_norm",
    "fd_M",
    "u_H",
    "oc_hlen",
    "tm_c_last_h",
    "tm_h_last_h",
}


def day_off(ts, t0=None):
    """MSK calendar day offset (UTC+3) relative to t0 or the minimum day in ts."""
    d = (np.asarray(ts).astype(np.int64) + 3 * 3600) // 86400
    return d - (d.min() if t0 is None else t0)
