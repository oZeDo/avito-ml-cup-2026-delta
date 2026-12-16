"""2-second empirical check of O(d) SVD basis alignment between beh_tr_d0_8 and beh_val_P."""
import numpy as np
from pathlib import Path

for name, d in [
    ("beh64_v2", Path("/dev/shm/cache_beh64_v2")),
    ("sppmi_w8_128d", Path("/dev/shm/cache_beh_sppmi_w8_128d")),
]:
    a_id = np.load(d / "beh_tr_d0_8_items.npy", mmap_mode="r")
    a_v = np.load(d / "beh_tr_d0_8_emb.npy", mmap_mode="r")
    b_id = np.load(d / "beh_val_P_items.npy", mmap_mode="r")
    b_v = np.load(d / "beh_val_P_emb.npy", mmap_mode="r")
    sample_a = np.asarray(a_id[:20000])
    pos_b = np.searchsorted(b_id, sample_a)
    ok = (pos_b < len(b_id)) & (b_id[np.minimum(pos_b, len(b_id) - 1)] == sample_a)
    idx_a = np.nonzero(ok)[0][:2000]
    idx_b = pos_b[ok][:2000]
    va = np.asarray(a_v[idx_a], dtype=np.float32)
    vb = np.asarray(b_v[idx_b], dtype=np.float32)
    va /= np.linalg.norm(va, axis=1, keepdims=True).clip(min=1e-8)
    vb /= np.linalg.norm(vb, axis=1, keepdims=True).clip(min=1e-8)
    direct_cos = float((va * vb).sum(axis=1).mean())
    direct_abs_cos = float(np.abs((va * vb).sum(axis=1)).mean())
    ga = (va[:500] @ va[:500].T).ravel()
    gb = (vb[:500] @ vb[:500].T).ravel()
    gram_corr = float(np.corrcoef(ga, gb)[0, 1])
    print(f"{name}: n_common={len(idx_a)} | direct_cos={direct_cos:.4f} (abs={direct_abs_cos:.4f}) | O(d)-inv_gram_corr={gram_corr:.4f}")
