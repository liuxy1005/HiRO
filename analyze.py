import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from scipy.stats import spearmanr
from tqdm import tqdm

from hiro.metrics import peak
from hiro.model import fuse, normalize
from hiro.run import autocast, dataset, frames, load_model, parser, report

STRENGTHS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
THRESHOLDS = (0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 0.99)


def hits(masks, points):
    h, w = masks.shape[-2:]
    x, y = (points * points.new_tensor([w, h])).long().T
    return masks[:, y.clamp_max(h - 1), x.clamp_max(w - 1)]


def identify(x, points, check_competitor=True):
    masks, valid = x["masks"][0], x["valid"][0]
    covered = hits(masks, torch.cat([points, points.mean(0, keepdim=True)])) & valid[:, None]
    ids = covered.all(1).nonzero().flatten()
    counts = covered[:, :-1].any(0)
    if ids.numel() != 1:
        return counts, None
    target = int(ids.item())
    if not check_competitor:
        return counts, target
    boxes = x["boxes"][0]
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    distinct = ~hits(masks[target : target + 1], centers)[0] & ~covered[:, -1] & valid
    return counts, target if distinct.any() else None


def degrade(x, target, fraction):
    modified = dict(x, masks=x["masks"].clone(), valid=x["valid"].clone())
    mask = modified["masks"][0, target]
    col, row = mask.T.nonzero(as_tuple=True)
    cut = round(len(col) * fraction)
    mask[row[cut:], col[cut:]] = False
    if not fraction:
        modified["valid"][0, target] = False
    return modified


def summarize(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0]} if rows else {}


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def static(model, data, args):
    manifest = None
    if args.pairs:
        with args.pairs.open(encoding="utf-8-sig") as f:
            entries = list(csv.DictReader(f))
        manifest = {int(e["index"]): e for e in entries}
        if len(manifest) != len(entries) or not manifest or min(manifest) < 0 or max(manifest) >= len(data):
            raise ValueError("Invalid or repeated sample indices")
    subsets, conditions = defaultdict(list), defaultdict(list)
    selection, reliability = [], []
    n_points = n_covered = n_observers = 0
    for index, (r, x, y, _) in enumerate(tqdm(frames(data, args), total=len(data))):
        points = y["points"][0].to(args.device)
        counts, target = identify(x, points, manifest is None)
        n_points += len(points)
        n_covered += int(counts.sum())
        n_observers += int(counts.any())
        if manifest is not None:
            if index not in manifest:
                continue
            pair = manifest[index]
            if (
                pair.get("path", r["path"]) != r["path"]
                or target != int(pair["target"])
                or x["valid"].sum() < 2
            ):
                raise ValueError(f"Pair disagrees with dataset or masks at index {index}")
        if target is None:
            continue
        gaze = points.mean(0)

        def error(heat):
            return float((peak(heat) - gaze).norm())

        for percent in (100, 75, 50, 25, 0):
            z = x if percent == 100 else degrade(x, target, percent / 100)
            with autocast(args):
                out = model(**z)
            p, q, s = out["probs"], out["conditional"], out["scene"]
            a, pf = out["arbitration"], float(p[0, -1])
            weight = model.strength * float(a[0]) * (1 - pf)
            objects = normalize((p[:, :-1, None, None] * q).sum(1))
            values = dict(
                gt_coverage_pct=100 * float(hits(z["masks"][0], points)[target].float().mean()),
                object_only=error(objects),
                scene=error(s),
                hiro=error(out["distribution"]),
                pf=pf,
                w_object_pct=100 * weight,
                w_scene_pct=100 * (1 - weight),
            )
            if percent:
                values.update(m_target=float(out["quality"][0, target]), p_target=float(p[0, target]))
            for strength in STRENGTHS:
                values[f"s_{strength:.2f}"] = error(fuse(p, q, s, a, strength))
            conditions[percent].append(values)
            if percent != 100:
                continue
            valid = x["valid"][0]
            ids = p[0, :-1].masked_fill(~valid, -1).argsort(descending=True, stable=True)
            rank = int((ids == target).nonzero().item()) + 1
            fallback = pf > float(p[0, ids[0]])
            selection.append(dict(index=index, path=r["path"], target=target, rank=rank, fallback=fallback))
            distances = dict(
                oracle=error(q[0, target]),
                predicted=error(q[0, ids[0]]),
                scene=values["scene"],
                hiro=values["hiro"],
            )
            for group in (
                "all",
                "correct" if rank == 1 else "incorrect",
                "fallback" if fallback else "object",
            ):
                subsets[group].append(distances)
            raw = out["scores"][0].softmax(0)
            mu = (x["confidence"] * out["quality"]).clamp(0, 1)
            for j in valid.nonzero().flatten().tolist():
                reliability.append(
                    dict(
                        index=index,
                        slot=j,
                        mu=float(mu[0, j]),
                        reliability=float(out["reliability"][0, j]),
                        raw=float(raw[j]),
                        adjusted=float(p[0, j]),
                    )
                )
    if not selection:
        raise ValueError("No eligible paired samples")
    save_csv(args.out / "paired.csv", selection)
    save_csv(args.out / "reliability.csv", reliability)
    ranks = np.array([r["rank"] for r in selection])
    quality = sorted(reliability, key=lambda r: r["mu"])
    tertiles = [
        float(np.median([r["reliability"] for r in group])) if len(group) else None
        for group in np.array_split(quality, 3)
    ]
    rho = spearmanr([r["raw"] for r in reliability], [r["adjusted"] for r in reliability]).statistic
    return dict(
        coverage=dict(
            samples=len(data),
            points=n_points,
            points_covered=n_covered,
            samples_covered=n_observers,
            point_pct=100 * n_covered / n_points,
            sample_pct=100 * n_observers / len(data),
        ),
        selection=dict(
            n=len(ranks),
            top1_pct=100 * float(np.mean(ranks == 1)),
            top2_pct=100 * float(np.mean(ranks <= 2)),
            mrr=float(np.mean(1 / ranks)),
            fallback_pct=100 * mean(r["fallback"] for r in selection),
        ),
        localization={k: dict(n=len(v), **summarize(v)) for k, v in subsets.items()},
        retained_pct={k: summarize(v) for k, v in conditions.items()},
        candidates=len(quality),
        reliability_medians=tertiles,
        spearman=float(rho) if np.isfinite(rho) else None,
    )


def temporal(model, data, args):
    tracks = defaultdict(lambda: dict(pairs=0, changed=0, frames=0))
    stats = {t: defaultdict(list) for t in THRESHOLDS}
    states = {}
    for r, x, y, contiguous in tqdm(frames(data, args), total=len(data)):
        key = r["track"]
        info = tracks[key]
        info["frames"] += 1
        matches = []
        for tau in THRESHOLDS:
            model.tau = tau
            with autocast(args):
                out = model(**x, state=states[tau] if contiguous else None)
            states[tau] = out["state"]
            links = out["links"][0, :-1]
            matches.append(links)
            distance = float((peak(out["distribution"]).cpu() - y["gaze"]).norm()) if y["inside"] else None
            stats[tau][key].append(
                (int((links >= 0).sum()), int(x["valid"].sum()) if contiguous else 0, distance)
            )
        if contiguous:
            info["pairs"] += 1
            info["changed"] += int((torch.stack(matches) != matches[0]).any())
    ranking = sorted(tracks, key=lambda k: (-tracks[k]["changed"] / max(1, tracks[k]["pairs"]), k))
    sensitive = ranking[: math.ceil(len(ranking) / 4)]
    save_csv(args.out / "tracks.csv", [dict(track=k, sensitive=k in sensitive, **tracks[k]) for k in ranking])

    def summary(keys):
        result = {}
        for t in THRESHOLDS:
            values = [v for k in keys for v in stats[t][k]]
            matched, possible, errors = zip(*values)
            inside = [e for e in errors if e is not None]
            result[t] = dict(
                match_pct=100 * sum(matched) / sum(possible) if sum(possible) else None,
                l2=mean(inside) if inside else None,
            )
        return dict(tracks=len(keys), frames=sum(tracks[k]["frames"] for k in keys), thresholds=result)

    return dict(full=summary(ranking), sensitive=summary(sensitive))


@torch.inference_mode()
def main():
    p = parser()
    p.add_argument("--pairs", type=Path, help="Fixed GF cohort CSV with index and target")
    args = p.parse_args()
    if args.pairs and args.dataset != "gf":
        p.error("--pairs is specific to GazeFollow")
    model = load_model(args)
    if (args.dataset, model.row) not in (("gf", 7), ("vat", 10)):
        raise ValueError("Use GazeFollow row 7 or VAT row 10")
    data, split = dataset(args, model)
    args.out.mkdir(parents=True, exist_ok=True)
    analyze = static if args.dataset == "gf" else temporal
    report(
        args.out / "analysis.json",
        dict(split=split, checkpoint=args.checkpoint.name, **analyze(model, data, args)),
    )


if __name__ == "__main__":
    main()
