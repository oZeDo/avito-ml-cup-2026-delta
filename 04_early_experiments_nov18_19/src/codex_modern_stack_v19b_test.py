"""Optional v19b TEST export after the full modern stack refit; invoked only with an explicit destination."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import polars as pl

from codex_modern_stack_v19b import ingredients,archive,Split,zs,PACK
from codex_export_cohort_families import postprocess,pair_sha


def build(output,weight):
    if output.exists():raise FileExistsError(output)
    stage=PACK/"modern"
    report=json.loads((stage/"refit_report.json").read_text())
    assert [r["part"] for r in report]==["all0","all1"] and all(r["fit_s1_feeds"]==29948 and r["fit_val_feeds"]==14423 for r in report)
    t=Split("test")
    original,_,rjl=ingredients(t,"L")
    raw=np.load(stage/"test.npy",mmap_mode="r")
    assert raw.shape==(t.c_off[-1],) and np.isfinite(raw).all()
    score=original+weight*(zs(raw.astype(np.float64),t)-rjl)
    with np.load(archive("codex_cohort_families_v1.npz")) as a:
        assert np.array_equal(a["test_offsets"],t.c_off) and np.array_equal(a["test_feed_ids"],t.col("feed_id"))
        assert np.array_equal(a["test_item_ids"],t.col("c_item"))
        meta=json.loads(a["manifest_utf8"].tobytes());perm=a["test_native_index_for_sample_row"]
        fid=np.repeat(t.col("feed_id"),t.M)[perm]; item=t.col("c_item")[perm]
        assert pair_sha(fid,item)==meta["sample"]["pair_sha256"]
        final=postprocess(score,a)[perm]
    assert np.isfinite(final).all()
    frame=pl.DataFrame({"feed_id":fid,"item_id":item,"score":final})
    assert frame.schema=={"feed_id":pl.Int32,"item_id":pl.Int32,"score":pl.Float32}
    temp=output.with_suffix(".tmp.parquet")
    frame.write_parquet(temp,compression="zstd")
    assert pl.read_parquet(temp).equals(frame)
    os.replace(temp,output)
    print("v19b replacement",weight,"rows",len(frame),"file",output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--weight",type=float,choices=(.20,.10),default=.20)
    a=p.parse_args();build(a.output,a.weight)
