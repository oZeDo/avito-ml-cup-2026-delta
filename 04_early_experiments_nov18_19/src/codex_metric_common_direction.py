"""Direct rank-one weight edit in the learned candidate/history cosine metric of v19b."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import normalize

import codex_v19_fp32_head as replay
from codex_modern_stack_inputs import digest
from common import Split


OUT = replay.W / "codex_metric_common_direction_v1"
SEED = 194711
ARMS = ("native", "common", "orthogonal")


def training_vectors():
    # The reference distribution is item embedding rows, independent of display count or targets.
    table = Split("train").emb()
    sample = np.random.default_rng(SEED).choice(len(table), 98304, replace=False)
    raw = np.asarray(table[sample], dtype=np.float32)
    nonzero = np.any(raw != 0, axis=1)
    x = normalize(torch.from_numpy(raw[nonzero]).double(), dim=1)
    return x[:65536], x[65536:], digest(sample)


@torch.no_grad()
def patches(net, empirical):
    assert net.ta2 == 64 and not net.ta2nl and not net.ta2_freeze and net.ta2k == 1
    fit, held, sample_sha = training_vectors()
    a, b = net.mA.weight.double(), net.mB.weight.double()
    transform = torch.eye(128, dtype=torch.float64) + .1 * (b @ a)
    unit = normalize(fit @ transform.T, dim=1)
    average = unit.mean(0)
    direction = normalize(average, dim=0)
    rng = torch.Generator().manual_seed(SEED + 1)
    alternate = torch.randn(128, generator=rng, dtype=torch.float64)
    alternate = normalize(alternate - direction * direction.dot(alternate), dim=0)
    assert abs(float(direction.dot(alternate))) < 1e-12
    # Project the requested attenuation onto the input subspace mA can actually modify.
    # Both arms change the same input response, the same tensor and the same number of weights.
    # The control sends the removed activation into an orthogonal output coordinate.
    if empirical:
        # Quantized catalog vectors are anisotropic. Minimize the requested
        # squared output error on unit-length transformed TRAIN vectors.
        scale = (fit @ transform.T).norm(dim=1, keepdim=True).clamp_min(1e-9)
        design = (fit @ a.T) / scale
        response = unit @ direction
        covariance = design.T @ design
        ridge = torch.eye(len(a), dtype=a.dtype) * (1e-6 * covariance.diag().mean())
        coefficient = -5 * torch.linalg.solve(covariance + ridge, design.T @ response)
    else:
        coefficient = -5 * (direction @ transform @ torch.linalg.pinv(a))
    changes = [torch.zeros_like(b), torch.outer(direction, coefficient), torch.outer(alternate, coefficient)]
    assert torch.allclose(changes[1].norm(), changes[2].norm())
    assert torch.allclose((changes[1] @ a).norm(), (changes[2] @ a).norm())
    weights = [(b + change).float().detach() for change in changes]
    mechanism = {}
    for arm, w in zip(ARMS, weights):
        t = torch.eye(128, dtype=torch.float64) + .1 * (w.double() @ a)
        embedding = normalize(held @ t.T, dim=1)
        mechanism[arm] = dict(mean_projection=float((embedding @ direction).mean()),
                              mean_cos_unrelated=float((embedding[::2][:len(embedding)//2] * embedding[1::2]).sum(1).mean()),
                              perturbation=float((t-transform).norm()),
                              changed_values=int((w != net.mB.weight).sum()))
    if empirical:
        assert mechanism["common"]["mean_projection"] < mechanism["native"]["mean_projection"]
    return weights, dict(sample_sha=sample_sha, fit=len(fit), held=len(held), empirical=empirical,
                         direction_sha=digest(direction.numpy()), train_mean_norm=float(average.norm()),
                         tensor="mB.weight", evaluation=mechanism)


class Compare(torch.nn.Module):
    def __init__(self, model, weights):
        super().__init__()
        self.model = model
        self.register_buffer("variants", torch.stack(weights))

    def forward(self, batch):
        scores = []
        for w in self.variants:
            self.model.mB.weight.copy_(w)
            scores.append(self.model(batch)[0])
        self.model.mB.weight.copy_(self.variants[0])
        return scores[0], torch.stack(scores[1:], dim=-1)


def score(tag, empirical):
    stamp = perf_counter()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    net, _, parent, _ = replay.load(tag)
    with torch.no_grad():
        weights, info = patches(net, empirical)
    dst = OUT / tag
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(dict(parent=parent, tensor="mB.weight", **dict(zip(ARMS, weights))), dst / "patch.pt")
    print("MECHANISM", tag, info, flush=True)
    v = Split("val")
    pred = replay.nn3_train.predict(Compare(net, weights).cuda(), replay.BlindVal("val", 256, caus=1),
                                    replay.data.Table("val"), cells=14000, aux=True, workers=0)
    assert pred.shape == (v.c_off[-1],3) and np.isfinite(pred).all()
    parity = replay.parity(pred[:,0], replay.reference(tag,v), v.c_off)
    np.save(dst / "scores.npy",pred)
    record = dict(tag=tag, parent=parent, evidence=info, parity=parity, arms=ARMS, pred_sha=digest(pred),
                  code_sha=replay.sha(Path(__file__)), patch_sha=replay.sha(dst / "patch.pt"),
                  keys=[digest(v.col("feed_id")),digest(v.col("c_item")),digest(v.c_off)],
                  seconds=perf_counter()-stamp, peak_gib=torch.cuda.max_memory_allocated()/2**30)
    (dst / "receipt.json").write_text(json.dumps(record,indent=2))
    print("DONE",tag,record["seconds"],record["peak_gib"],flush=True)


def evaluate(empirical, folder=None, arms=ARMS, interpretation=None):
    from codex_evaluate_frozen import zs
    from codex_modern_stack_v19b import ingredients, EXPECTED
    from codex_quick_rank_screen import paired_delta
    from codex_recent_embedding_residual import population
    from codex_tie_metrics import tie_metrics
    v = Split("val")
    folder = OUT if folder is None else folder
    baseline = ingredients(v,"L")[0]
    scores = {arm:baseline.copy() for arm in arms}
    members = {}
    for tag in replay.TAGS:
        dst = folder / tag
        receipt = json.loads((dst / "receipt.json").read_text())
        pred = np.load(dst / "scores.npy", mmap_mode="r")
        native = replay.reference(tag,v).astype(np.float64)
        assert receipt["pred_sha"] == digest(pred) and receipt["tag"] == tag
        if empirical is not None:
            assert receipt["evidence"].get("empirical", False) == empirical
        assert receipt["parent"] == replay.sha(replay.W / ("nn_" + tag + "_last.pt"))
        if "patch_sha" in receipt:
            assert receipt["patch_sha"] == replay.sha(dst / "patch.pt")
        else:
            assert receipt["program_sha"] == replay.sha(dst / "program.json")
        assert tuple(receipt["arms"]) == arms
        assert receipt["keys"] == [digest(v.col("feed_id")),digest(v.col("c_item")),digest(v.c_off)]
        for j,arm in enumerate(arms[1:],1):
            corrected = native + (pred[:,j].astype(np.float64) - pred[:,0])
            scores[arm] += .075 * (zs(corrected,v) - zs(native,v))
        members[tag] = receipt
    metric = {k:tie_metrics(v.col("c_target"),x,v.c_off).pessimistic for k,x in scores.items()}
    clean = np.load(replay.W / "x_fut_val.npy",mmap_mode="r")[v.c_off[:-1],0] <= 0
    first,late,_ = population(v)
    slices = dict(clean=np.flatnonzero(clean), sep22=first[clean[first]], sep24=late[clean[late]])
    assert abs(metric["native"][clean].mean()-EXPECTED["L"]) < 1e-10
    users = np.where(v.col("user_id")>0,v.col("user_id"),-1-v.col("feed_id").astype(np.int64))
    results = {}
    for name,ids in slices.items():
        comparisons = {}
        for a,b in ((arms[1],arms[0]),(arms[2],arms[0]),(arms[1],arms[2])):
            comparisons[a+"_minus_"+b] = paired_delta((metric[a]-metric[b])[ids],users[ids])
        results[name] = dict(ndcg={k:float(x[ids].mean()) for k,x in metric.items()},paired=comparisons)
    output = dict(members=members, validation=results, interpretation=interpretation or
                  "The orthogonal arm redirects the same rank-one input response. Both perturbations have the same Frobenius norm.")
    (folder / "result.json").write_text(json.dumps(output,indent=2,allow_nan=False))
    print(json.dumps(results,indent=2),flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action",choices=["score","evaluate"])
    ap.add_argument("--tag",choices=replay.TAGS)
    ap.add_argument("--empirical",action="store_true")
    args = ap.parse_args()
    if args.empirical:
        OUT = replay.W / "codex_metric_common_direction_empirical_v1"
    if args.action == "score":
        if args.tag is None: ap.error("score requires --tag")
        score(args.tag, args.empirical)
    else:
        evaluate(args.empirical)
