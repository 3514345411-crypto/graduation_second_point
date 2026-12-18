"""Indoor sequence retrieval using the upstream SeqNet heads."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from seqNet import seqNet


def windows(t, length, step, tolerance):
    """Return target times and causal indices. Never bridge a missing keyframe."""
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
            or (np.diff(t) <= 0).any() or length < 1 or not 0 <= tolerance < step):
        raise ValueError("Check timestamps (strictly increasing seconds), length, step and tolerance")
    ticks = t[0] + step * np.arange(1, int(np.floor((t[-1]-t[0])/step + 1e-9)) + 1)
    ids = t.searchsorted(ticks, side="right") - 1
    if len(ids) < length:
        raise ValueError("Trajectory is shorter than a full window")
    grid = np.lib.stride_tricks.sliding_window_view(ticks, length)
    idx = np.lib.stride_tricks.sliding_window_view(ids, length)
    valid = (grid - t[idx] <= tolerance).all(axis=1)
    if not valid.any():
        raise ValueError("No complete windows. Check time units or frame gaps.")
    return grid[valid], idx[valid]


def load(path, config):
    with np.load(path, allow_pickle=False) as z:
        run = str(z["run"].item()).strip()
        t, xy, desc = z["t"].astype(float), z["xy"].astype(float), z["desc"].astype("f")
    if not run or xy.shape != (len(t), 2) or desc.ndim != 2 or len(desc) != len(t):
        raise ValueError(f"{path}: expected run, t[N], xy[N,2], desc[N,D]")
    if not (np.isfinite(xy).all() and np.isfinite(desc).all() and (np.linalg.norm(desc, axis=1)>0).all()):
        raise ValueError("Nonfinite data or zero descriptors")
    grid, idx = windows(t, config["length"], config["step"], config["tolerance"])
    end = grid[:, -1]
    pos = np.stack([np.interp(end, t, col) for col in xy.T], axis=1)
    return dict(run=run, desc=desc, idx=idx, grid=grid, frame_t=t[idx], t=end, xy=pos)


def require_separate(a, b):
    common = set(a).intersection(b)
    if common:
        raise ValueError(f"Run IDs overlap: {common}")


class Visual(nn.Module):
    def __init__(self, channels, dim, length, kernel):
        super().__init__()
        if not 1 <= kernel <= length:
            raise ValueError("Require 1 <= kernel <= length")
        self.global_head = seqNet(channels, dim, length, kernel)
        self.local_head = seqNet(channels, dim, 1, 1)

    def forward(self, x):
        g = F.normalize(self.global_head(x))
        l = F.normalize(self.local_head(x.flatten(0, 1)))
        return g, l.reshape(*x.shape[:2], -1)


def align(cost, band, penalty=.05):
    """Batched symmetric DTW. A diagonal move consumes two time steps."""
    k, length, other = cost.shape
    if length != other or band < 0 or penalty < 0:
        raise ValueError("Require square costs and nonnegative band and penalty")
    if band == 0:
        return cost.diagonal(axis1=1, axis2=2).mean(1)
    dp = np.full((k, length+1, length+1), np.inf)
    dp[:, 0, 0] = 0
    for i in range(1, length+1):
        for j in range(max(1, i-band), min(length, i+band)+1):
            c = cost[:, i-1, j-1]
            side = np.minimum(dp[:, i-1, j], dp[:, i, j-1]) + c + penalty
            dp[:, i, j] = np.minimum(dp[:, i-1, j-1] + 2*c, side)
    return dp[:, -1, -1] / (2*length)


def retrieve(db, local, q, frames, k, band):
    # Global and local descriptors are unit vectors. No coordinates enter retrieval.
    top = np.argsort(-(db @ q), kind="stable")[:k]
    cost = np.linalg.norm(local[top, :, None, :] - frames[None, None, :, :], axis=-1)
    return {"global": top,
            "diagonal": top[np.argsort(align(cost, 0), kind="stable")],
            "dtw": top[np.argsort(align(cost, band), kind="stable")]}


def make_model(config, device):
    return Visual(*(config[key] for key in ("channels", "dim", "length", "kernel"))).to(device)


def batch(run, indices, device):
    return torch.from_numpy(run["desc"][run["idx"][indices]]).to(device)


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    config = {key: getattr(args, key) for key in ["length", "step", "tolerance", "dim", "kernel"]}
    ref, query = [load(p, config) for p in (args.ref, args.query)]
    require_separate([ref["run"]], [query["run"]])
    config["channels"] = ref["desc"].shape[1]
    if query["desc"].shape[1] != config["channels"] or not 0 <= args.pos < args.neg:
        raise ValueError("Check descriptor dimensions and 0 <= pos < neg")
    model = make_model(config, args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        triples = []
        for a in rng.permutation(len(query["xy"])):
            dist = np.linalg.norm(ref["xy"] - query["xy"][a], axis=1)
            negs = np.flatnonzero(dist >= args.neg)
            if dist.min() <= args.pos and len(negs):
                triples.append((a, dist.argmin(), rng.choice(negs)))
        if not triples:
            raise ValueError("No valid cross-run triplets. Check map registration and radii.")
        total = 0.
        for start in range(0, len(triples), args.batch):
            a, p, n = np.array(triples[start:start+args.batch]).T
            x = torch.cat([batch(query, a, args.device), batch(ref, p, args.device),
                           batch(ref, n, args.device)])
            global_v, local_v = model(x)
            # Only the last frame has the window endpoint label.
            loss = F.triplet_margin_loss(*global_v.chunk(3), margin=.2)
            loss += F.triplet_margin_loss(*local_v[:, -1].chunk(3), margin=.2)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()*len(a)
        print(f"epoch={epoch+1} triplets={len(triples)} loss={total/len(triples):.6f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=config, state=model.state_dict(), runs=[ref["run"], query["run"]],
                    settings=vars(args)), args.out)


@torch.inference_mode()
def encode(model, run, args):
    chunks = []
    for start in range(0, len(run["t"]), args.batch):
        x = batch(run, slice(start, start+args.batch), args.device)
        chunks.append(tuple(t.cpu().numpy() for t in model(x)))
    g, l = [np.concatenate(parts) for parts in zip(*chunks)]
    if any(not np.isfinite(arr).all() or (np.linalg.norm(arr, axis=-1)<1e-6).any() for arr in (g, l)):
        raise ValueError("Invalid model outputs")
    return dict(v=g, vl=l, **{k: run[k] for k in ("xy", "t", "run", "grid", "frame_t")})


def evaluate(args):
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    ref, query = [load(p, config) for p in (args.ref, args.query)]
    require_separate(ckpt["runs"] + [ref["run"]], [query["run"]])
    if any(run["desc"].shape[1] != config["channels"] for run in (ref, query)):
        raise ValueError("Wrong descriptor dimension for checkpoint")
    model = make_model(config, args.device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    db, q = [encode(model, run, args) for run in (ref, query)]
    k = min(args.k, len(db["v"]))
    ranks = {name: [] for name in ("global", "diagonal", "dtw")}
    covered = 0
    for g, l, xy in zip(q["v"], q["vl"], q["xy"]):
        for name, idx in retrieve(db["v"], db["vl"], g, l, k, args.band).items():
            ranks[name].append(idx)
        covered += int(np.linalg.norm(db["xy"]-xy, axis=1).min() <= args.radius)
    count = len(q["v"])
    results = dict(queries=count, references=len(db["v"]), k=k, radius=args.radius,
                   band=args.band, coverage=covered/count, config=config)
    for name, idx in ranks.items():
        errors = np.linalg.norm(db["xy"][np.asarray(idx)]-q["xy"][:, None], axis=-1)
        stats = {f"R@{r}": float((errors[:, :r].min(1) <= args.radius).mean())
                 for r in sorted({1, min(5, k), min(10, k), k})}
        stats.update(mean_m=float(errors[:, 0].mean()), p95_m=float(np.percentile(errors[:, 0], 95)))
        results[name] = stats
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder/"reference.npz", **db)
    np.savez(folder/"query.npz", **q)
    np.savez(folder/"ranks.npz", **ranks, pred_xy=db["xy"][np.array(ranks["dtw"])[:, 0]])
    report = json.dumps(results, indent=2)
    (folder/"metrics.json").write_text(report, encoding="utf8")
    print(report)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    tr = sub.add_parser("train", help="train global and single-frame heads on two runs")
    ev = sub.add_parser("eval", help="export visual descriptors and compare rankings")
    ev.add_argument("checkpoint")
    for cmd in (tr, ev):
        cmd.add_argument("ref", help="reference run .npz")
        cmd.add_argument("query", help="independent training or test run .npz")
        cmd.add_argument("--out", required=True, help="checkpoint file (train) or folder (eval)")
        cmd.add_argument("--device", default="cpu")
        cmd.add_argument("--batch", type=int, default=32)
    for key, default in dict(length=8, kernel=3, dim=256, epochs=10, seed=42, pos=1.,
                             neg=3., step=.5, tolerance=.15, lr=.001).items():
        tr.add_argument("--"+key, type=type(default), default=default)
    ev.add_argument("--k", default=20, type=int)
    ev.add_argument("--band", default=1, type=int)
    ev.add_argument("--radius", default=1., type=float)
    args = parser.parse_args(argv)
    if args.batch < 1:
        parser.error("batch must be positive")
    if args.action == "train":
        if min(args.epochs, args.dim, args.lr) <= 0:
            parser.error("epochs, dim and lr must be positive")
        return train(args)
    if args.k < 1 or args.radius <= 0 or args.band < 0:
        parser.error("k and radius must be positive and band must be nonnegative")
    return evaluate(args)


if __name__ == "__main__":
    main()
