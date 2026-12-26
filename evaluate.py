import json

import torch
from tqdm import tqdm

from hiro.metrics import aggregate, measure, peak
from hiro.run import autocast, dataset, frames, load_model, parser, report


@torch.inference_mode()
def main():
    args = parser().parse_args()
    model = load_model(args)
    data, split = dataset(args, model)
    args.out.mkdir(parents=True, exist_ok=True)
    state = None
    rows = []
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for i, (r, x, y, contiguous) in enumerate(tqdm(frames(data, args), total=len(data))):
            with autocast(args):
                pred = model(**x, state=state if contiguous else None)
            state = pred["state"]
            heat = pred["distribution"][0].cpu()
            row = dict(
                index=i,
                path=r["path"],
                track=r.get("track"),
                inside=bool(y["inside"]),
                inout=float(pred["inout"][0]),
                xy=peak(heat).tolist(),
            )
            if row["inside"]:
                row.update(measure(args.dataset, heat, y))
            rows.append(row)
            f.write(json.dumps(row, allow_nan=False) + "\n")
    values = dict(
        dataset=args.dataset,
        split=split,
        checkpoint=args.checkpoint.name,
        row=model.row,
        partial=args.allow_partial,
        partial_training=model.partial_training,
        skipped=data.skipped,
        **aggregate(args.dataset, rows),
    )
    report(args.out / "metrics.json", values)


if __name__ == "__main__":
    main()
