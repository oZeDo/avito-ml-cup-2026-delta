import numpy as np, json, os

CACHE = os.environ.get("AVITO_CACHE_DIR", "./cache")
RAW = os.environ.get("AVITO_RAW_DIR", "./competition")
_DT = {"i32": np.int32, "i8": np.int8, "i16": np.int16, "f32": np.float32}


class Split:
    """Lazy memmap access to the flattened cache of one split."""

    def __init__(self, name):
        self.name = name
        self.d = f"{CACHE}/{name}"
        with open(f"{self.d}/meta.json", "r", encoding="utf-8") as fp:
            self.meta = json.load(fp)
        self.n = self.meta["feeds"]
        self._c = {}
        self.M = np.asarray(self.col("M"))
        self.H = np.asarray(self.col("H"))
        self.c_off = np.zeros(self.n + 1, np.int64)
        np.cumsum(self.M, out=self.c_off[1:])
        self.h_off = np.zeros(self.n + 1, np.int64)
        np.cumsum(self.H, out=self.h_off[1:])

    def col(self, key):
        if key in self._c:
            return self._c[key]
        for fn in os.listdir(self.d):
            parts = fn.rsplit(".", 1)
            if parts[0] == key and len(parts) == 2 and parts[1] in _DT:
                a = np.memmap(f"{self.d}/{fn}", dtype=_DT[parts[1]], mode="r")
                if key == "user_emb":
                    a = a.reshape(-1, 128)
                if key == "c_f":
                    a = a.reshape(-1, 5)
                self._c[key] = a
                return a
        raise KeyError(key)

    def emb(self):
        with open(f"{RAW}/{self.name}/item_embeddings/data.meta", "r", encoding="utf-8") as fp:
            meta = json.load(fp)
        return np.memmap(f"{RAW}/{self.name}/item_embeddings/data.memmap", dtype=np.int8, mode="r",
                         shape=tuple(meta["shape"]))

    def feed_of_row(self):
        return np.repeat(np.arange(self.n, dtype=np.int32), self.M)


def ndcg_groups(target, score, offsets):
    """Per-feed NDCG with pessimistic ties. offsets: len n+1 row offsets (rows grouped contiguously)."""
    out = np.empty(len(offsets) - 1)
    maxm = int(np.diff(offsets).max())
    disc = 1.0 / np.log2(np.arange(maxm) + 2)
    cdisc = np.concatenate([[0], np.cumsum(disc)])
    for i in range(len(out)):
        a, b = offsets[i], offsets[i + 1]
        t = target[a:b]
        s = score[a:b]
        k = int(t.sum())
        if k == 0:
            out[i] = 1.0
            continue
        order = np.lexsort((t, -s))
        out[i] = (t[order] * disc[: b - a]).sum() / cdisc[k]
    return out
