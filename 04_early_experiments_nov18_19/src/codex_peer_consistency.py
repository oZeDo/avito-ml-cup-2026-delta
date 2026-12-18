"""Compare full-model WSP5 fine-tuning with and without candidate-context consistency."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F


W = Path("C:/Users/xkito/avito_work")
OUT = W / "codex_peer_consistency_v1"
SRC = W / "codex_same_item_user_day_v1"
PROGRAM = W / "codex_cut15_branch_program_v1"
HIST = ("cx_tref_ce21", "cx_tref_w21")
PROD = ("s5_g2e", "s5_g2f")
MODES = ("ce", "consistency")
SEED = 907752
STEPS = 1024
LR = 2e-5
CELLS = 4400
TEMPERATURE = 1.
KL_WEIGHT = .5
DROP = .25
EMBED_BANK = OUT / "train_embeddings.npy"


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(obj, indent=2, allow_nan=False))
    part.replace(path)


def prepare():
    from common import Split
    from codex_modern_stack_inputs import digest, used
    from nn3_data import make_batches

    OUT.mkdir(exist_ok=True)
    s, val = Split("train"), Split("val")
    source = np.load(SRC / "feeds.npy")
    assert digest(source) == read(SRC / "plan.json")["source_sha"]
    fri = np.load(W / "codex_dense_f5_teacher_v1" / "fri_feeds.npy")
    sat = np.load(W / "codex_sparse_weekend_reference_v1" / "sat_feeds.npy")
    protect = np.unique(np.r_[s.col("user_id")[np.r_[fri, sat]], val.col("user_id")])
    protect = protect[protect > 0]
    flag = np.load(W / "train_rand_feeds.npy", mmap_mode="r")
    uid = s.col("user_id")
    source = source[flag[source] & ~np.isin(uid[source], protect)]
    days = (s.col("ts")[source].astype("i8") + 10800) // 86400
    assert np.all(days == np.datetime64("2026-09-17", "D").astype(int))
    assert np.unique(uid[source]).size == len(source)
    batches = make_batches(s.M, source, CELLS, True, SEED, 48)
    if len(batches) < STEPS:
        batches += make_batches(s.M, source, CELLS, True, SEED + 1, 48)
    chosen = batches[:STEPS]
    assert len(chosen) == STEPS
    feeds = np.concatenate(chosen)
    offsets = np.r_[0, np.cumsum([len(batch) for batch in chosen])]
    embeds = used(s, np.unique(np.r_[feeds, fri, sat]))
    np.savez(OUT / "schedule.npz", feeds=feeds, offsets=offsets, embeddings=embeds)
    save(OUT / "plan.json", dict(steps=STEPS, rf_pool=len(source), presented_feeds=len(feeds),
                               unique_feeds=len(np.unique(feeds)), rows=int(s.M[feeds].sum()),
                               feeds_sha=digest(feeds), offsets_sha=digest(offsets), protected=len(protect),
                               embedding_sha=digest(embeds), dropout=DROP, kl_weight=KL_WEIGHT, lr=LR))
    print(read(OUT / "plan.json"), flush=True)


def pack_embeddings(root=OUT):
    from common import Split
    from codex_modern_stack_inputs import digest

    with np.load(root / "schedule.npz") as schedule:
        indices = schedule["embeddings"]
    key = digest(indices)
    assert key == read(root / "plan.json")["embedding_sha"]
    raw = Split("train").emb()
    bank = root / EMBED_BANK.name
    temporary = bank.with_suffix(".partial.npy")
    data = np.lib.format.open_memmap(temporary, mode="w+", dtype=raw.dtype,
                                     shape=(len(indices), raw.shape[1]))
    for start in range(0, len(indices), 250_000):
        part = slice(start, start + 250_000)
        data[part] = raw[indices[part]]
    check = np.linspace(0, len(indices) - 1, 4096).astype("i8")
    np.testing.assert_array_equal(data[check], raw[indices[check]])
    data.flush()
    del data
    temporary.replace(bank)
    save(bank.with_suffix(".json"), {"embedding_sha": key})
    print("Packed", len(indices), "training embeddings", flush=True)


def embedding_table(data, indices, root=OUT):
    bank = root / EMBED_BANK.name
    meta = bank.with_suffix(".json")
    if not bank.exists() or not meta.exists() or (
        read(meta)["embedding_sha"] != read(root / "plan.json")["embedding_sha"]
    ):
        return data.Table("train", used=indices)
    from common import Split

    class PackedTable(data.Table):
        def __init__(self):
            count = Split("train").emb().shape[0]
            rows = np.load(bank, mmap_mode="c")
            assert rows.shape == (len(indices), 128)
            self.remap = torch.full((count,), -1, dtype=torch.int32, device="cuda")
            self.remap[torch.from_numpy(indices).cuda()] = torch.arange(len(indices), dtype=torch.int32, device="cuda")
            self.E = torch.from_numpy(rows).cuda()

    return PackedTable()


class CandidateContext:
    def __init__(self, model):
        self.mask = None
        self.hooks = [layer.self_.register_forward_pre_hook(self.mask_keys, with_kwargs=True)
                      for layer in model.layers]

    def mask_keys(self, module, args, kwargs):
        if self.mask is not None:
            kwargs["key_padding_mask"] = self.mask
        return args, kwargs

    def sample(self, valid, gen):
        values = torch.rand(valid.shape, generator=gen, device=valid.device).masked_fill(~valid, -1)
        keep = values >= DROP
        keep.scatter_(1, values.argmax(dim=1, keepdim=True), True)
        self.mask = ~keep

    def close(self):
        for hook in self.hooks:
            hook.remove()


def rank_loss(logits, click, valid, weight=None):
    count = click.sum(1).long()
    disc = torch.arange(2, logits.shape[1] + 2, device=logits.device).float().log2().reciprocal().cumsum(0)
    q = logits.masked_fill(~valid, -1e4).log_softmax(1)
    values = -torch.sum(click * q, dim=1) / disc[(count - 1).clamp_min(0)]
    return values.mean() if weight is None else (weight * values).mean()


def load_branch(tag, apply_program=True):
    from codex_branch_weight_program import ScaledRanker

    if tag in HIST:
        import codex_prefix_preference as ref
        model, bias = ref.load(tag, ref.read(ref.OUT / "ready.json"))
    else:
        import codex_v19_fp32_head as replay
        from nn3_model import PosBias
        ck = torch.load(W / f"nn_{tag}_last.pt", map_location="cpu", weights_only=True)
        model, _, _, _ = replay.load(tag)
        bias = PosBias(ck["args"]["bias"])
        bias.load_state_dict(ck["bias"], strict=True)
        model, bias = model.cuda(), bias.cuda()
    if apply_program:
        physical = np.array(read(PROGRAM / "fit.json")["coefficients"], dtype="f4")
        patch = ScaledRanker(model, np.vstack((np.zeros_like(physical), physical)))
        with torch.no_grad():
            for i, (key, group) in enumerate(zip(patch.params, patch.groups)):
                model.get_parameter(key).copy_(getattr(patch, f"base_{i}") * (1. + float(physical[group])))
    return model.eval(), bias


def readers(tag, embeddings, root=OUT):
    if tag in HIST:
        import codex_prefix_preference as ref
        train = ref.Thursday("train", 256, caus=1).open()
        return train, embedding_table(ref.pre.data, embeddings, root), ref.pre.data
    import codex_v19_fp32_head as replay
    from codex_v19_approx import RoutedFeeds

    train = RoutedFeeds("train", 256, caus=1).open()
    return train, embedding_table(replay.data, embeddings, root), replay.data


@torch.no_grad()
def score(tag, model, table):
    if tag in HIST:
        import codex_cut15_branch_program as branch
        ref = branch.ref
        train = ref.pre.TemporalFeeds("train", 256, caus=1, query_only=True).open()
        paths = {"18": ref.STRONG / "fri_feeds.npy", "19": ref.WEEKEND / "sat_feeds.npy"}
        return {day: ref.predict(model, train, table, np.load(path), cells=22000, workers=0)
                for day, path in paths.items()}
    import codex_v19_fp32_head as replay

    v = replay.BlindVal("val", 256, caus=1)
    return {"official": replay.nn3_train.predict(model, v, replay.data.Table("val"), cells=30000, workers=0)}


def train(tag, mode, *, auxiliary=None, result_root=OUT, schedule_root=OUT,
          reader_factory=readers, weight_key=None, learning_rate=LR, warmup=32,
          batch_auxiliary=None, input_perturbation=None, weight_probe=None,
          model_extension=None, extension_lr_scale=1., gradient_filter=None):
    from codex_modern_stack_inputs import digest
    from torch.utils.data import DataLoader

    start = perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, bias = load_branch(tag)
    initial_parameters = [*model.parameters(), *bias.parameters()]
    if model_extension is not None:
        model = model_extension(model).cuda()
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    plan = read(schedule_root / "plan.json")
    steps = plan["steps"]
    with np.load(schedule_root / "schedule.npz") as schedule:
        f, o, emb = (schedule[k] for k in ("feeds", "offsets", "embeddings"))
        weight = None if weight_key is None else schedule[weight_key]
    assert digest(f) == plan["feeds_sha"] and digest(o) == plan["offsets_sha"]
    assert digest(emb) == plan["embedding_sha"]
    batches = list(np.split(f, o[1:-1]))
    if weight is not None:
        assert weight.shape == f.shape and digest(weight) == plan["weight_sha"]
        weight_feeds, first_weight = np.unique(f, return_index=True)
        weight_values = weight[first_weight]
        np.testing.assert_array_equal(weight_values[np.searchsorted(weight_feeds, f)], weight)
    reader, table, data = reader_factory(tag, emb, schedule_root)
    assert reader.ca_ok[f].all()
    dest = result_root / tag / mode
    dest.mkdir(parents=True, exist_ok=True)
    # Use fork so already opened, read-only memmaps remain shared by data workers.
    pack = data.BatchDS(reader, batches, seed=SEED, as_np=True)
    stream = DataLoader(pack, batch_size=None, num_workers=2, multiprocessing_context="fork",
                        collate_fn=data._ident, prefetch_factor=3)
    params = [*model.parameters(), *bias.parameters()]
    if weight_probe is not None:
        assert auxiliary is None and batch_auxiliary is None and input_perturbation is None and mode != "consistency"
        probed = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    parameter_groups = params
    if model_extension is not None:
        initial = {id(p) for p in initial_parameters}
        added = [p for p in model.parameters() if id(p) not in initial]
        assert added and initial.issubset({id(p) for p in params})
        parameter_groups = [{'params': initial_parameters}, {'params': added}]
    opt = torch.optim.AdamW(parameter_groups, lr=learning_rate, weight_decay=.01, fused=True)
    gen = torch.Generator(device="cuda").manual_seed(SEED + 11)
    peer = CandidateContext(model)
    fields = ("C", "H", "U", "cm", "hm", "c_ok", "h_ok", "cc", "hc", "et", "es", "f", "hour", "rf", "ca")
    for step, batch in enumerate(stream):
        g = table.to_gpu({k: torch.from_numpy(v) for k, v in batch.items()})
        net = {k: g[k] for k in fields}
        valid = g["cm"].bool()
        click = g["y"].float() * valid
        opt.param_groups[0]["lr"] = learning_rate * min((step + 1) / warmup, 1.) * (1 - .65 * step / steps)
        if model_extension is not None:
            opt.param_groups[1]["lr"] = opt.param_groups[0]["lr"] * extension_lr_scale
        if weight_probe is not None:
            rng_before_forward = torch.cuda.get_rng_state()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            clean = model(net)[0].float()
            position_bias = bias(g)
            if mode == "consistency":
                peer.sample(valid, gen)
                thinned = model(net)[0].float()
                peer.mask = None
            elif input_perturbation is not None:
                thinned = model(input_perturbation(net))[0].float()
        observed = clean + position_bias.float()
        selected_weight = None
        if weight is not None:
            chosen = np.searchsorted(weight_feeds, batch["fid"])
            np.testing.assert_array_equal(weight_feeds[chosen], batch["fid"])
            selected_weight = torch.from_numpy(weight_values[chosen]).cuda()
        cost = rank_loss(observed, click, valid, selected_weight)
        if auxiliary is not None:
            cost = cost + auxiliary(clean, observed, click, valid)
        if batch_auxiliary is not None:
            cost = cost + batch_auxiliary(clean, observed, click, valid, g)
        if mode == "consistency" or input_perturbation is not None:
            target = (clean.detach() / TEMPERATURE).masked_fill(~valid, -1e4).softmax(1)
            logits = (thinned / TEMPERATURE).masked_fill(~valid, -1e4).log_softmax(1)
            cost += KL_WEIGHT * -(target * logits).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        cost.backward()
        if weight_probe is not None:
            with weight_probe(probed):
                torch.cuda.set_rng_state(rng_before_forward)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    perturbed = model(net)[0].float() + bias(g).float()
                second = rank_loss(perturbed, click, valid, selected_weight)
                second.backward()
            if step == 0:
                print("WEIGHT_PROBE_FIRST", float(cost.detach()), float(second.detach()), flush=True)
        if gradient_filter is not None:
            gradient_filter(model, bias, step)
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        with torch.no_grad():
            for a, b in zip(ema.parameters(), model.parameters()):
                a.lerp_(b, max(.01, 1 / (step + 2)))
        if (step + 1) % 128 == 0:
            assert torch.isfinite(cost)
            print(tag, mode, step + 1, float(cost.detach()), round(perf_counter() - start, 1), flush=True)
    assert step + 1 == steps
    peer.close()
    torch.save(ema.state_dict(), dest / "last.pt")
    if mode == "ce":
        frozen, _ = load_branch(tag)
        np.savez(dest / "parent.npz", **score(tag, frozen, table))
    np.savez(dest / "scores.npz", **score(tag, ema, table))
    print("DONE", tag, mode, round(perf_counter() - start, 1), flush=True)


def received(tag, key, modes=MODES, root=OUT):
    report = {}
    for mode in modes:
        folder = (OUT if mode == "ce" else root) / tag / mode
        with np.load(folder / "scores.npz") as archive:
            report[mode] = archive[key].astype("f8")
    with np.load(OUT / tag / "ce" / "parent.npz") as archive:
        report["parent"] = archive[key].astype("f8")
    return report


def native_history(tag):
    import codex_prefix_preference as ref

    assert tag in HIST
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, _ = load_branch(tag, apply_program=False)
    with np.load(OUT / "schedule.npz") as schedule:
        table = embedding_table(ref.pre.data, schedule["embeddings"])
    np.savez(OUT / f"{tag}_native.npz", **score(tag, model, table))


def evaluate(*, modes=MODES, root=OUT, primary="consistency", protocol=None, control="ce",
             schedule_root=OUT):
    from codex_cumulative_choice_data import base
    from codex_quick_rank_screen import paired_delta
    from codex_tie_metrics import tie_metrics
    from common import ndcg_groups

    report = {}
    for date in ("18", "19", "official"):
        extra = {}
        if date == "official":
            import codex_branch_candidate as branch

            s, feeds, anchor = base(date)
            offsets = s.c_off
            y = s.col("c_target")
            clean = np.load(W / "x_fut_val.npy", mmap_mode="r")[offsets[:-1], 0] <= 0
            days = (s.col("ts")[feeds].astype("i8") + 10800) // 86400
            cohorts = {d: clean & (days == np.datetime64(f"2026-09-{d}", "D").astype(int))
                       for d in ("22", "24")}
            cohorts["both"] = cohorts["22"] | cohorts["24"]
            z = lambda x: branch.zs(x, s)
            reference = W / "codex_numeric_candidate_v1" / "per_feed.npz"
            reference_key = "ordinary_wsp"
            weight = .075
            for tag in PROD:
                path = branch.OUT / tag / "ordinary.npy"
                extra[tag] = np.load(path, mmap_mode="r")[:, 0].astype("f8")
        else:
            import codex_cut15_branch_program as branch

            ref = branch.ref
            s = ref.Split("train")
            if date == "18":
                _, feeds, anchor = base("friday")
                reference = PROGRAM / "fri_per_feed.npz"
                reference_key = "edit"
            else:
                feeds = np.load(ref.WEEKEND / "sat_feeds.npy")
                anchor = np.load(ref.WEEKEND / "sat_sparse_score.npy").astype("f8")
                query = np.load(ref.LATE / "query_union.npy")
                index = np.searchsorted(query, feeds)
                np.testing.assert_array_equal(query[index], feeds)
                old_rows = ref.row_ids(ref.off(s.M[query])[index], s.M[feeds])
                for tag in HIST:
                    extra[tag] = branch.archived(old_rows, tag)
                reference = None
            lengths = s.M[feeds]
            offsets = ref.off(lengths)
            y = s.col("c_target")[ref.row_ids(s.c_off[feeds], lengths)]
            z = lambda x: ref.slate_z(x, offsets, lengths)[0]
            cohorts = {date: np.ones(len(feeds), dtype=bool)}
            weight = .4

        tags = PROD if date == "official" else HIST
        change = {mode: np.zeros_like(anchor, dtype="f8") for mode in modes}
        for tag in tags:
            fitted = received(tag, date, modes, root)
            parent = fitted["parent"]
            physical = parent
            if date == "official":
                native = branch.replay.reference(tag, s).astype("f8")
                np.testing.assert_allclose(weight * (z(physical) - z(native)), extra[tag], rtol=0, atol=1e-7)
            elif date == "18":
                np.testing.assert_array_equal(parent, branch.load("fri", tag, 0)[:, 1])
            else:
                with np.load(OUT / f"{tag}_native.npz") as orig:
                    native = orig[date].astype("f8")
                branch.check_native(native, extra[tag])
                physical = extra[tag] + (parent - native)
                anchor += weight * (z(physical) - z(extra[tag]))
            zp = z(physical)
            for mode in modes:
                change[mode] += weight * (z(physical + .5 * (fitted[mode] - parent)) - zp)

        metric = (lambda a: ndcg_groups(y, a, offsets)) if date == "official" else (
            lambda a: tie_metrics(y, a, offsets).pessimistic)
        scores = {"wsp5": metric(anchor)}
        scores.update({key: metric(anchor + d) for key, d in change.items()})
        if reference is not None:
            with np.load(reference) as frozen:
                np.testing.assert_array_equal(scores["wsp5"], frozen[reference_key])
        user = s.col("user_id")[feeds].astype("i8")
        user = np.where(user > 0, user, -1 - s.col("feed_id")[feeds].astype("i8"))
        for cohort, mask in cohorts.items():
            contrasts = [(m, "wsp5") for m in modes] + [(m, control) for m in modes if m != control]
            paired = {f"{a}-{b}": paired_delta((scores[a] - scores[b])[mask], user[mask]) for a, b in contrasts}
            report[cohort] = dict(scores={k: float(v[mask].mean()) for k, v in scores.items()}, paired=paired)
            print(cohort, paired[f"{primary}-wsp5"], paired[f"{primary}-{control}"], flush=True)
        np.savez_compressed(root / f"{date}_feeds.npz", feeds=feeds, user=user, **cohorts, **scores)
    protocol = protocol or ("Same physical WSP5 start, inferred randomized TRAIN feeds from Sep17, 1024 steps. During an extra "
                "forward keep every query and mask one common random 25% of candidate attention keys within all "
                "candidate layers. Match the clean list probabilities with a stop-gradient target. CE control "
                "keeps the supervised and positional objectives. Apply half of each learned correction to its "
                "own member only: two 0.4 chronological members and two 0.075 production members.")
    save(root / "result.json", dict(protocol=protocol, schedule=read(schedule_root / "plan.json"), metrics=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "pack", "train", "native", "evaluate"))
    parser.add_argument("tag", choices=(*HIST, *PROD), nargs="?")
    parser.add_argument("mode", choices=MODES, nargs="?")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "pack":
        pack_embeddings()
    elif args.action == "native":
        native_history(args.tag)
    elif args.action == "evaluate":
        evaluate()
    else:
        train(args.tag, args.mode)
