from pathlib import Path

import numpy as np
import torch
from PIL import Image

from hiro.data import candidates, inputs
from hiro.metrics import peak
from hiro.run import autocast, load_model, parser, report


@torch.inference_mode()
def main():
    p = parser(prediction=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True, help="Directory with the mask and metadata pair")
    p.add_argument("--head", type=float, nargs=4, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--eye", type=float, nargs=2, required=True)
    args = p.parse_args()
    head, eye = torch.tensor(args.head), torch.tensor(args.eye)
    if not (
        0 <= min(args.head + args.eye) and max(args.head + args.eye) <= 1 and (head[2:] > head[:2]).all()
    ):
        p.error("Expected a normalized xyxy head box and xy eye point")
    model = load_model(args)
    image = Image.open(args.image).convert("RGB")
    objects = candidates(args.masks, dict(path=args.image.name))
    x = inputs(image, head, eye, objects, model.side)
    with autocast(args):
        pred = model(**{k: v[None].to(args.device) for k, v in x.items()})
    heat = pred["distribution"][0].cpu()
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "distribution.npy", heat.numpy())
    overlay = Image.fromarray(np.uint8(heat.numpy() / float(heat.max()) * 200)).resize(image.size)
    Image.composite(Image.new("RGB", image.size, "#ff3814"), image, overlay).save(args.out / "overlay.png")
    result = dict(xy=peak(heat).tolist(), inout=float(pred["inout"][0]))
    for key in ("probs", "reliability", "arbitration"):
        if key in pred:
            result[key] = pred[key][0].tolist()
    report(args.out / "prediction.json", result)


if __name__ == "__main__":
    main()
