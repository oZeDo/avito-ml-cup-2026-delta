"""Compare rank and logit calibration across frozen horizon reconstructions."""
import argparse

import numpy as np
import torch

from codex_modern_stack_inputs import digest
from codex_peer_consistency import W, read, save
from codex_quick_rank_screen import paired_delta
from common import Split, ndcg_groups


OUT = W/"codex_wsp_rank_scale_fusion_v1"
FAMILIES = ("wsp5","all35","pilot16","v20a")
DOMAINS = ("ordinary","public","private")
MODES = ("score","gaussian","reciprocal","learned")
NAME = "sub_wsp5_rank_gaussian_20261118.parquet"
PROTOCOL = (
    "Same four submitted or deployable recipes, reconstructed under ordinary, "
    "Public-like and Private-like observation horizons. Every recipe is standardized "
    "per feed. Compare native scores, a half mix with Gaussian rank quantiles, a half "
    "mix with reciprocal ranks 1/(3+rank), and a convex learned mixture of all three "
    "representations across families. Equal midranks for tied scores. Fit recipe "
    "weights on one day and all three versions of that day using K/IDCG listwise CE. "
    "Held day and known users are excluded in every horizon. Use the same weights "
    "in all conditions."
)


def transform(v, split):
    from scipy.special import ndtri
    from codex_evaluate_frozen import zs

    groups = split.feed_of_row()
    order = np.lexsort((-v,groups))
    x,g = v[order],groups[order]
    edges = np.flatnonzero(np.r_[True,(x[1:]!=x[:-1])|(g[1:]!=g[:-1]),True])
    mid = np.repeat(.5*(edges[1:]+edges[:-1]-1),np.diff(edges))-split.c_off[g]
    gaussian,reciprocal = np.empty_like(v),np.empty_like(v)
    gaussian[order] = ndtri(1-(mid+.5)/split.M[g])
    reciprocal[order] = 1/(mid+3)
    raw = zs(v,split)
    return np.column_stack((raw,.5*(raw+zs(gaussian,split)),.5*(raw+zs(reciprocal,split))))


def prepare():
    import codex_branch_candidate as b
    import codex_three_parquet_forensics as files
    from codex_all35_physical_wsp import PILOT
    from codex_all35_physical_wsp_eval import family_deltas
    from codex_v20a_horizons import OUT as RECIPE
    from codex_wsp_all35_blend import archived_scores
    from codex_cumulative_choice_data import base

    s,_,ordinary = base("official")
    ref = read(b.OUT/"stress.json")
    y = s.col("c_target")
    result,raw,proof = [],[],{}
    for env in DOMAINS:
        all35,clean = archived_scores(s,env)
        if env=="ordinary":
            wsp = ordinary
            v20 = files.original("v20a",s)
        else:
            base_folder = b.PUBLIC if env=="public" else b.PRIVATE
            wsp = np.load(base_folder/"ensemble_cut.npy").astype("f8")+b.corrections(s,env)[:,0]
            v20 = np.load(RECIPE/f"{env}.npy")
            assert digest(v20)==read(RECIPE/f"{env}.json")["score_sha"]
            np.testing.assert_allclose(ndcg_groups(y,wsp,s.c_off)[clean].mean(),
                                       ref[env]["clean"]["ndcg"]["fitted"],atol=5e-12,rtol=0)
        _,delta,_ = family_deltas(s,env,PILOT)
        pilot = all35+delta[:,0]
        recipes = [wsp,all35,pilot,v20]
        feature = np.asarray([transform(v,s) for v in recipes],dtype="f4").transpose(1,0,2)
        assert np.isfinite(feature).all()
        raw.append(recipes)
        result.append(feature)
        proof[env] = {k:digest(v) for k,v in zip(FAMILIES,recipes)}
    day = (s.col("ts").astype("i8")+10800)//86400 - np.datetime64("2026-09-01","D").astype("i8")+1
    user = s.col("user_id").astype("i8")
    user = np.where(user>0,user,-1-s.col("feed_id").astype("i8"))
    OUT.mkdir(exist_ok=True)
    np.savez(OUT/"panel.npz",features=result,raw=raw,day=day,user=user,clean=clean)
    save(OUT/"proof.json",proof)
    print("PANEL",len(s.M),int(s.c_off[-1]),flush=True)


def fit(source,mode):
    torch.set_num_threads(2)
    s = Split("val")
    with np.load(OUT/"panel.npz") as p:
        x,raw,user,day,clean = (p[k] for k in ("features","raw","user","day","clean"))
    index = MODES.index(mode)
    x = x.reshape(*x.shape[:2],-1) if mode=="learned" else x[...,index].copy()
    x = torch.from_numpy(x).cuda()
    shape = x.shape[-1]
    weights = torch.nn.Parameter(torch.zeros(shape,device="cuda"))
    lr = .025
    optimizer = torch.optim.AdamW([weights],lr=lr)
    y = s.col("c_target")
    y_gpu = torch.as_tensor(np.array(y),dtype=torch.float32,device="cuda")
    held = clean&(day==46-source)
    fit = clean&(day==source)&~np.isin(user,user[held])
    feeds = np.flatnonzero(fit)
    discount = (torch.arange(int(s.M.max()),device="cuda").float()+2).log2().reciprocal().cumsum(0)
    rng = np.random.default_rng(211230)
    for step in range(420):
        ids = rng.choice(feeds,80,replace=False)
        slots = np.arange(s.M[ids].max())
        valid = slots[None,:]<s.M[ids,None]
        rows = torch.from_numpy(np.where(valid,s.c_off[ids,None]+slots[None,:],s.c_off[ids,None])).cuda()
        valid = torch.from_numpy(valid).cuda()
        pred = x[step%len(DOMAINS),rows]@weights.softmax(0)
        click = y_gpu[rows]*valid
        idcg = discount[(click.sum(1).long()-1).clamp_min(0)]
        logp = pred.masked_fill(~valid,-1e4).log_softmax(1)
        loss = -(click*logp).sum(1).div(idcg).mean()+.001*weights.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        p = weights.softmax(0)
        predicted = (x@p).cpu().numpy()
    result,gains = {},[]
    for i,k in enumerate(DOMAINS):
        metric = ndcg_groups(y,predicted[i],s.c_off)
        wsp,pilot = (ndcg_groups(y,raw[i,FAMILIES.index(name)],s.c_off)
                     for name in ("wsp5","pilot16"))
        result[k] = dict(vs_wsp5=paired_delta((metric-wsp)[held],user[held]),
                         vs_pilot=paired_delta((metric-pilot)[held],user[held]))
        gains.append((metric-wsp)[held])
    np.savez(OUT/f"{source}_{mode}.npz",gain=gains,user=user[held])
    save(OUT/f"{source}_{mode}.json",dict(weights=p.detach().cpu().tolist(),held=46-source,
                                         metric=result,source_feeds=len(feeds)))
    print("DONE",source,mode,flush=True)


def evaluate():
    output = {}
    for day in (22,24):
        models = {m:read(OUT/f"{day}_{m}.json") for m in MODES}
        with np.load(OUT/f"{day}_score.npz") as p:
            control,user = p["gain"],p["user"]
        contrasts = {}
        for mode in MODES[1:]:
            with np.load(OUT/f"{day}_{mode}.npz") as p:
                np.testing.assert_array_equal(user,p["user"])
                contrasts[mode] = {env:paired_delta(v,user)
                                  for env,v in zip(DOMAINS,p["gain"]-control)}
        output[str(46-day)] = dict(models=models,against_score=contrasts)
    save(OUT/"result.json",dict(protocol=PROTOCOL,days=output,proof=read(OUT/"proof.json")))
    print("RESULT",output,flush=True)


def build():
    from unittest.mock import patch

    import polars as pl
    import codex_branch_candidate as b
    import codex_three_parquet_forensics as files
    from codex_all35_physical_wsp import OUT as PHYSICAL, PILOT
    from codex_all35_physical_wsp_eval import family_deltas
    from codex_all35_physical_wsp_pilot_build import NAME as PILOT_FILE, check_reconstruction

    validation = read(OUT/"result.json")
    picked = [validation["days"][day]["models"]["gaussian"] for day in ("22","24")]
    assert all(v["vs_pilot"]["delta"]>0 for record in picked for v in record["metric"].values())
    weight = np.mean([v["weights"] for v in picked],axis=0)
    assert np.all(weight>=0) and abs(weight.sum()-1)<1e-6
    weight /= weight.sum()
    s,sample,permutation = files.setup()
    rule = files.rule(s)
    all35,baseline,parents,_ = check_reconstruction(s,sample,permutation,rule)
    wsp5 = files.original("v19b",s)+b.corrections(s,"test")[:,0]
    _,delta,_ = family_deltas(s,"test",PILOT)
    pilot = all35+delta[:,0]
    v20 = files.original("v20a",s)
    files.NAMES["pilot16"] = PILOT_FILE.removesuffix(".parquet")
    with patch.object(files,"SUB",PHYSICAL):
        parents["pilot16"] = files.load_file("pilot16",sample,permutation)
    parents["v20a"] = files.load_file("v20a",sample,permutation)
    sources = (wsp5,all35,pilot,v20)
    parity = {}
    for name,scores in zip(FAMILIES,sources):
        rounded = files.cast_post(scores,s,rule)
        if name=="pilot16":
            original = parents["all35"][0].astype("f8")
            rounded = (original+(rounded.astype("f8")-baseline)).astype("f4")
        check = files.difference(rounded,parents[name][0],s)
        assert check["max_abs_score_error"]<1e-5 and check["same_first"]==s.n, (name,check)
        parity[name] = check
    fused = sum(w*transform(v,s)[:,1] for w,v in zip(weight,sources))
    final = files.cast_post(fused,s,rule)
    assert np.isfinite(final).all() and s.n==28595 and len(final)==sample.height==2904806
    data = sample.with_columns(pl.Series("score",final[permutation],dtype=pl.Float32))
    dst = OUT/NAME
    tmp = dst.with_suffix(".partial.parquet")
    data.write_parquet(tmp,compression="zstd")
    replay = pl.read_parquet(tmp)
    assert replay.equals(data) and replay.schema==sample.schema
    assert replay.select(files.KEYS).equals(sample.select(files.KEYS))
    assert not replay.select(files.KEYS).is_duplicated().any() and replay.null_count().row(0)==(0,0,0)
    assert "c_target" not in s._c and "c_pos" not in s._c
    tmp.replace(dst)
    receipt = dict(file=NAME,sha256=files.sha(dst),bytes=dst.stat().st_size,rows=sample.height,
                   feeds=s.n,families=FAMILIES,weights=weight.tolist(),validation=picked,
                   parents={m:parents[m][1] for m in FAMILIES},parity=parity,
                   impact_vs_pilot=files.difference(final,parents["pilot16"][0],s))
    save(OUT/"submission.json",receipt)
    print("PARQUET",receipt["sha256"],receipt["bytes"],flush=True)


def build_transfer_patch():
    import lzma
    from unittest.mock import patch

    import polars as pl
    import codex_branch_candidate as b
    import codex_three_parquet_forensics as f
    from codex_all35_physical_wsp import OUT as PHYSICAL

    s,sample,perm = f.setup()
    info = read(OUT/"submission.json")
    f.NAMES.update(wsp5=b.NAME.removesuffix(".parquet"),all35="sub_cx_all35r3j_stack40",
                   pilot16="sub_all35_wsp5_pilot16_20261119")
    inputs = {}
    for key in FAMILIES:
        folder = next(d for d in (f.SUB,b.OUT,PHYSICAL,PHYSICAL/"references")
                      if (d/(f.NAMES[key]+".parquet")).is_file())
        with patch.object(f,"SUB",folder):
            inputs[key], proof = f.load_file(key,sample,perm)
        assert proof["sha256"]==info["parents"][key]["sha256"]
    eps = np.random.default_rng(0).random(sample.height)*1e-5
    raw = [(inputs[k].astype("f8")-eps).astype("f4").astype("f8") for k in FAMILIES]
    fusion = sum(w*transform(v,s)[:,1] for w,v in zip(info["weights"],raw))
    no_post = (np.empty(0,dtype="i8"),np.empty(0,dtype="i8"),np.empty(0))
    approx = f.cast_post(fusion,s,no_post)
    up, down, _ = f.rule(s)
    owner = s.feed_of_row()
    block = np.zeros(s.n,dtype=bool)
    block[owner[np.r_[up,down]]] = True
    approx[block[owner]] = inputs["pilot16"][block[owner]]
    approx = approx[perm]
    exact = pl.read_parquet(OUT/NAME,columns=["score"])["score"].to_numpy()
    changed = exact.view("u4") ^ approx.view("u4")
    path = OUT/"submission_patch.npy.xz"
    with lzma.open(path,"wb",preset=5) as store:
        np.save(store,changed)
    patched = (approx.view("u4")^changed).view("f4")
    np.testing.assert_array_equal(patched,exact)
    result = dict(approx=digest(approx),exact=digest(exact),patch_sha=f.sha(path),
                  bytes=path.stat().st_size,changed_rows=int((changed!=0).sum()))
    save(OUT/"submission_patch.json",result)
    print("PATCH",result,flush=True)


def sensitivity():
    """Measure the effect of each component at the already shipped weights."""
    s = Split("val")
    with np.load(OUT/"panel.npz") as panel:
        features,pilot,day,user,clean = (panel[k] for k in ("features","raw","day","user","clean"))
    weights = np.asarray(read(OUT/"submission.json")["weights"])
    variants = {"equal":np.ones(len(weights))/len(weights)}
    for i,family in enumerate(FAMILIES):
        modified = weights.copy()
        modified[i] = 0.
        variants[f"without_{family}"] = modified/modified.sum()
    labels = s.col("c_target")
    masks = {str(d):clean&(day==d) for d in (22,24)}
    masks["both"] = masks["22"]|masks["24"]
    result = {}
    for i,env in enumerate(DOMAINS):
        ranking = features[i]
        gaussian = ranking[:,:,1]
        baseline = ndcg_groups(labels,gaussian@weights,s.c_off)
        reference = ndcg_groups(labels,pilot[i,FAMILIES.index("pilot16")],s.c_off)
        scores = {k:gaussian@w for k,w in variants.items()}
        scores["same_weights_raw_scale"] = ranking[:,:,0]@weights
        outcome = {k:ndcg_groups(labels,v,s.c_off) for k,v in scores.items()}
        result[env] = {
            k:dict(final_vs_pilot=paired_delta((baseline-reference)[m],user[m]),
                   variants_vs_final={name:paired_delta((v-baseline)[m],user[m])
                                      for name,v in outcome.items()})
            for k,m in masks.items()
        }
    save(OUT/"sensitivity.json",dict(weights=weights.tolist(),horizons=result))
    print("SENSITIVITY",{
        k:{name:round(v["delta"],7) for name,v in panel["both"]["variants_vs_final"].items()}
        for k,panel in result.items()},flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","evaluate","build","transfer-patch","sensitivity",*MODES))
    p.add_argument("day",nargs="?",type=int,choices=(22,24))
    a = p.parse_args()
    if a.action=="prepare":
        prepare()
    elif a.action=="evaluate":
        evaluate()
    elif a.action=="build":
        build()
    elif a.action=="transfer-patch":
        build_transfer_patch()
    elif a.action=="sensitivity":
        sensitivity()
    else:
        fit(a.day,a.action)
