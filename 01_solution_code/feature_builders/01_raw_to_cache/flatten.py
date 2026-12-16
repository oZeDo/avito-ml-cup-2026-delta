"""Flatten parquet feeds into raw binary column files for fast random access."""
import sys, glob, os, json, time
import numpy as np, pyarrow.parquet as pq, pyarrow as pa
R = os.environ.get("AVITO_RAW_DIR", "./competition")
OUT = os.environ.get("AVITO_CACHE_DIR", "./cache")
def flat(col, dtype):
    col = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    return col.flatten().to_numpy(zero_copy_only=False).astype(dtype, copy=False)
def lens(col):
    col = col.combine_chunks()
    off = col.offsets.to_numpy()
    return np.diff(off).astype(np.int32)
def run(split):
    files = sorted(glob.glob(f"{R}/{split}/impressions/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found matching {R}/{split}/impressions/*.parquet (set AVITO_RAW_DIR).")
    d = f"{OUT}/{split}"; os.makedirs(d, exist_ok=True)
    names = ["feed_id.i32","ts.i32","user_id.i32","M.i32","H.i32","user_emb.i8","c_item.i32","c_emb.i32","c_cat.i8","c_f.f32","h_item.i32","h_emb.i32","h_cat.i8","h_et.i8","h_es.i8"]
    has_t = split != "test"; has_p = split == "train"
    if has_t: names.append("c_target.i8")
    if has_p: names.append("c_pos.i16")
    fh = {n: open(f"{d}/{n}", "wb") for n in names}
    nf = nc = nh = 0; t0 = time.time()
    for i, f in enumerate(files):
        t = pq.read_table(f)
        fh["feed_id.i32"].write(t["feed_id"].to_numpy().astype(np.int32).tobytes())
        fh["ts.i32"].write(t["timestamp"].to_numpy().astype(np.int32).tobytes())
        fh["user_id.i32"].write(t["user_id"].to_numpy().astype(np.int32).tobytes())
        M = lens(t["item_id"]); H = lens(t["history__item_id"])
        fh["M.i32"].write(M.tobytes()); fh["H.i32"].write(H.tobytes())
        ue = flat(t["user_embedding"], np.int8); assert len(ue) == 128*len(M)
        fh["user_emb.i8"].write(ue.tobytes())
        fh["c_item.i32"].write(flat(t["item_id"], np.int32).tobytes())
        fh["c_emb.i32"].write(flat(t["item_id__embedding_idx"], np.int32).tobytes())
        fh["c_cat.i8"].write(flat(t["category_id"], np.int8).tobytes())
        F = np.stack([flat(t[f"f{k}"], np.float32) for k in range(1,6)], axis=1)
        assert F.shape[0] == M.sum()
        fh["c_f.f32"].write(np.ascontiguousarray(F).tobytes())
        fh["h_item.i32"].write(flat(t["history__item_id"], np.int32).tobytes())
        fh["h_emb.i32"].write(flat(t["history__item_id__embedding_idx"], np.int32).tobytes())
        fh["h_cat.i8"].write(flat(t["history__category_id"], np.int8).tobytes())
        fh["h_et.i8"].write(flat(t["history__event_type"], np.int8).tobytes())
        fh["h_es.i8"].write(flat(t["history__event_source"], np.int8).tobytes())
        if has_t: fh["c_target.i8"].write(flat(t["target"], np.int8).tobytes())
        if has_p: fh["c_pos.i16"].write(flat(t["pos"], np.int16).tobytes())
        nf += len(M); nc += int(M.sum()); nh += int(H.sum())
        if i % 32 == 0: print(split, i, len(files), nf, nc, nh, f"{time.time()-t0:.0f}s", flush=True)
    for h in fh.values(): h.close()
    with open(f"{d}/meta.json", "w", encoding="utf-8") as fp:
        json.dump({"feeds": nf, "cands": nc, "hist": nh}, fp)
    print("done", split, nf, nc, nh, flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
