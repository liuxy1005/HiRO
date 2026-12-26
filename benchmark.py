import time
from collections import defaultdict
from itertools import islice
from statistics import mean

import torch

from hiro.run import autocast, dataset, frames, load_model, parser, report


class Timer:
    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"
        if self.cuda:
            torch.cuda.set_device(torch.device(device).index or 0)
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(14)] if self.cuda else []
        self.marks = []

    def mark(self, name):
        if self.cuda:
            stamp = self.events[len(self.marks)]
            stamp.record()
        else:
            stamp = time.perf_counter()
        self.marks.append((name, stamp))

    def finish(self):
        self.mark("fusion")
        if self.cuda:
            self.marks[-1][1].synchronize()
        ms = defaultdict(float)
        for (_, a), (name, b) in zip(self.marks, self.marks[1:]):
            ms[name] += a.elapsed_time(b) if self.cuda else 1000 * (b - a)
        self.marks.clear()
        return ms

    def attach(self, model):
        stages = [
            (model.fusion, "encoding"),
            (model.backbone, "backbone"),
            (model.inout_head, "encoding"),
            (model.relations, "relations"),
            (model.temporal, "temporal"),
            (model.reliability, "reliability"),
            (model.selection, "localization"),
            (model.arbitration, "fusion"),
            (model.localizer, "localization"),
        ]
        return [
            module.register_forward_hook(lambda m, x, y, label=name: self.mark(label))
            for module, name in stages
        ]


@torch.inference_mode()
def main():
    p = parser()
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--frames", type=int, default=200)
    args = p.parse_args()
    model = load_model(args)
    if (args.dataset, model.row) not in (("gf", 7), ("vat", 10)):
        p.error("Table VIII requires GF row 7 or VAT row 10")
    data, split = dataset(args, model)
    if args.warmup < 0 or args.frames <= 0 or args.frames + args.warmup > len(data):
        p.error("Invalid timing window")
    timer = Timer(args.device)
    handles = timer.attach(model)
    times, state = [], None
    stream = islice(frames(data, args), args.warmup + args.frames)
    with autocast(args):
        for i, (_, x, _, contiguous) in enumerate(stream):
            timer.mark("start")
            state = model(**x, state=state if contiguous else None)["state"]
            row = timer.finish()
            if i >= args.warmup:
                times.append(row)
    for handle in handles:
        handle.remove()
    parts = {k: mean(r[k] for r in times) for k in times[0]}
    total = sum(parts.values())
    groups = dict(
        feature_encoding=parts["backbone"] + parts["encoding"],
        hierarchical_reasoning=parts["relations"] + parts["localization"],
        reliability_aware_inference=parts["reliability"] + parts["fusion"],
        temporal_reasoning=parts.get("temporal"),
    )
    report(
        args.out / "runtime.json",
        dict(
            dataset=args.dataset,
            split=split,
            frames=len(times),
            device=torch.cuda.get_device_name() if timer.cuda else args.device,
            bf16=args.bf16,
            components_ms=groups,
            details_ms=parts,
            total_ms=total,
            fps=1000 / total,
        ),
    )


if __name__ == "__main__":
    main()
