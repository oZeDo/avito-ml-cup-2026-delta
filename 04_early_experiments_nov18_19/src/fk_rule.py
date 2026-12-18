"""Fork: explicit post-processing for the same-user later-feed leak.
apply_fut(scores, split): candidates seen in the HISTORY of the user's later feed -> top of the feed;
candidates that are again CANDIDATES in a later feed (so not viewed in between) -> bottom of the feed."""
import sys, json, numpy as np

sys.path.insert(0, "E:/avito/src")
from common import Split, ndcg_groups

W = "C:/Users/xkito/avito_work"
_names = json.load(open(f"{W}/x_fut_names.json"))


def apply_fut(scores, split, up=True, down=True, verbose=False):
    S = Split(split); F = np.load(f"{W}/x_fut_{split}.npy"); c = {n: i for i, n in enumerate(_names)}
    s = np.asarray(scores, dtype=np.float64).copy(); fr = S.feed_of_row()
    lo = np.minimum.reduceat(s, S.c_off[:-1])[fr]; hi = np.maximum.reduceat(s, S.c_off[:-1])[fr]; rng = (hi - lo) + 1e-6
    views = F[:, [c[f"fut_h{g}"] for g in range(7)]].sum(1)          # all event groups except group 7 (et=10, impression-like)
    m_up = views > 0; m_dn = (F[:, c["fut_cand"]] > 0) & ~m_up
    if up: s[m_up] = hi[m_up] + rng[m_up] * (1 + np.minimum(views[m_up], 50) / 50)
    if down: s[m_dn] = lo[m_dn] - rng[m_dn]
    if verbose: print(f"  fut rule on {split}: boosted rows {int(m_up.sum())}, demoted rows {int(m_dn.sum())}, feeds touched {len(np.unique(fr[m_up | m_dn]))}")
    return s.astype(np.float32)


if __name__ == "__main__":
    S = Split("val"); y = np.asarray(S.col("c_target")).astype(np.float32)
    for nm in sys.argv[1:] or ["nn_v2_val.npy"]:
        p = np.load(f"{W}/{nm}"); p = p[:, 0] if p.ndim == 2 else p
        b = ndcg_groups(y, p, S.c_off).mean()
        for up, dn in ((True, False), (False, True), (True, True)):
            q = apply_fut(p, "val", up, dn, verbose=(up and dn))
            print(f"{nm}: base {b:.5f}  up={up} down={dn}: {ndcg_groups(y, q, S.c_off).mean():.5f}  delta {ndcg_groups(y, q, S.c_off).mean() - b:+.5f}")
    F = np.load(f"{W}/x_fut_test.npy"); c = {n: i for i, n in enumerate(_names)}; T = Split("test")
    v = F[:, [c[f"fut_h{g}"] for g in range(7)]].sum(1) > 0
    print("test: rows boosted", int(v.sum()), "feeds", len(np.unique(T.feed_of_row()[v])), "of", T.n, "| val feeds", S.n)
