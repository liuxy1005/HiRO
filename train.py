import json
import math
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from hiro import HiRO
from hiro.data import VIDEO
from hiro.encoder import Backbone
from hiro.loss import objective
from hiro.run import (
    ENCODERS,
    autocast,
    dataset,
    device_batch,
    initialize,
    parser,
    state,
)


def batches(loader, batch_size):
    group = []
    for clip in loader:
        for i, frame in enumerate(clip):
            group.append((i == 0, frame))
            if len(group) == batch_size:
                yield group
                group = []
    if group:
        yield group


def train_epoch(model, loader, optimizer, ema, args):
    model.train()
    total = seen = 0
    params = [p for p in model.parameters() if p.requires_grad]
    groups = batches(loader, args.batch)
    for group in tqdm(groups, total=math.ceil(len(loader.dataset.rows) / args.batch)):
        optimizer.zero_grad(set_to_none=True)
        memory = previous = None
        segment = 0
        for i, (start, (x, y)) in enumerate(group):
            if start:
                memory = previous = None
            x, y = device_batch(x, args.device), device_batch(y, args.device)
            with autocast(args):
                pred = model(**x, state=memory)
            loss, previous = objective(
                pred, x, y, previous, model.row, args.dataset in VIDEO, args.alpha, args.beta, args.lambda_o
            )
            memory = pred["state"]
            segment = segment + loss
            if i == len(group) - 1 or group[i + 1][0]:
                (segment / len(group)).backward()
                total += segment.detach().item()
                segment = 0
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for k, v in state(model).items():
                ema[k].lerp_(v, 1 - args.ema)
        seen += len(group)
    return total / seen


def main():
    p = parser(training=True)
    init = p.add_mutually_exclusive_group(required=True)
    init.add_argument("--spatial-init")
    init.add_argument("--init", help="Transfer a native HiRO checkpoint")
    init.add_argument("--scratch", action="store_true", help="Random task heads")
    p.add_argument("--encoder", choices=ENCODERS, default="dinov3")
    p.add_argument("--row", type=int, choices=range(11))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--clip", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--min-lr", type=float, default=1e-7)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--lambda-o", type=float, default=0.2)
    p.add_argument("--strength", type=float, default=0.2)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.row is None:
        args.row = 10 if args.dataset in VIDEO else 7
    if min(args.epochs, args.batch, args.clip) < 1 or (args.row >= 8 and min(args.clip, args.batch) < 2):
        p.error("Use positive sizes and at least two frames for temporal learning")
    if args.out.exists() and any(args.out.iterdir()):
        p.error("Choose an empty output directory for each run")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = dict(side=704, output=128, count=10, row=args.row, strength=args.strength, tau=args.tau)
    model = HiRO(Backbone(args.encoder, args.weights, args.repo), **config)
    if not args.scratch:
        initialize(model, args.spatial_init or args.init, bool(args.spatial_init))
    data, split = dataset(args, model, True, args.clip if args.row >= 8 else 1)
    loader = DataLoader(data, batch_size=1, shuffle=True, num_workers=args.workers)
    model.to(args.device)
    ema = {k: v.clone() for k, v in state(model).items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, args.epochs - 1), args.min_lr)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, ema, args)
        record = dict(epoch=epoch, loss=loss, lr=optimizer.param_groups[0]["lr"])
        print(record, flush=True)
        torch.save(
            dict(
                format="hiro-v1",
                model=ema,
                encoder=args.encoder,
                config=config,
                dataset=args.dataset,
                split=split,
                epoch=epoch,
                partial=args.allow_partial,
            ),
            args.out / f"epoch_{epoch:02d}.pt",
        )
        with (args.out / "epochs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        schedule.step()


if __name__ == "__main__":
    main()
