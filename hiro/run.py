import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import VIDEO, GazeData, follows
from .encoder import Backbone
from .model import HiRO

ENCODERS = ("dinov3", "dinov2", "dinov1", "swin_t", "convnext_t")
SPATIAL = (
    "fusion.",
    "scale_fusion.",
    "head_token.",
    "fov_token.",
    "inout_token.",
    "direction_head.",
    "transformer.",
    "inout_head.",
    "localizer.global_head.",
    "hires.",
    "hires_refine.",
    "scene_residual.",
)
LEGACY = {
    "direction_head.head": "direction_head",
    "chong_residual": "scene_residual",
    "scale_fusion.proj_4": "scale_fusion.shallow",
    "scale_fusion.proj_8": "scale_fusion.middle",
    "scale_fusion.proj_12": "scale_fusion.deep",
    "scale_fusion.raw_w4": "scale_fusion.shallow_weight",
    "scale_fusion.raw_w8": "scale_fusion.middle_weight",
}


def parser(training=False, prediction=False):
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True, help="Frozen backbone state dict")
    p.add_argument("--repo", type=Path, help="Local DINOv2 or DINOv3 repository")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    if not training:
        p.add_argument("--checkpoint", type=Path, required=True)
    if not prediction:
        p.add_argument("dataset", choices=["gf", "vat", "childplay", "goo"])
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--workers", type=int, default=0)
        p.add_argument("--allow-partial", action="store_true")
        if not training:
            p.add_argument("--split", choices=["test", "val", "testdense", "testsparse"])
    return p


def state(model):
    return {k: v for k, v in model.state_dict().items() if not k.startswith("backbone.")}


def initialize(model, path, spatial):
    path = Path(path)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    target = state(model)
    if spatial:
        data = obj.get("ema", obj.get("model", obj))
        subset = {}
        for k, v in data.items():
            for prefix, replacement in LEGACY.items():
                if k.startswith(prefix):
                    k = replacement + k[len(prefix) :]
                    break
            if k.startswith(SPATIAL) and k in target and v.shape == target[k].shape:
                subset[k] = v
        if not any(k.startswith("transformer.") for k in subset):
            raise ValueError("No compatible spatial transformer parameters")
        model.load_state_dict(subset, strict=False)
        print(f"Initialized {len(subset)} spatial tensors from {path.name}")
    else:
        if obj.get("format") != "hiro-v1" or obj["encoder"] != model.backbone.name:
            raise ValueError("Expected a HiRO checkpoint with the same backbone")
        if obj["model"].keys() != target.keys():
            raise ValueError("Incomplete or incompatible HiRO state")
        model.load_state_dict(obj["model"], strict=False)


def load_model(args):
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt.get("format") != "hiro-v1":
        raise ValueError("Use train.py --spatial-init for older spatial weights")
    backbone = Backbone(ckpt["encoder"], args.weights, args.repo)
    model = HiRO(backbone, **ckpt["config"])
    if ckpt["model"].keys() != state(model).keys():
        raise ValueError("Checkpoint key mismatch")
    model.load_state_dict(ckpt["model"], strict=False)
    model.partial_training = ckpt.get("partial", False)
    return model.to(args.device).eval()


def dataset(args, model, training=False, clip=1):
    if args.dataset not in VIDEO and model.row > 7:
        raise ValueError("Table II rows 8–10 require a video dataset")
    if training:
        split = "oneshot" if args.dataset == "goo" else "train"
    else:
        split = args.split or ("testdense" if args.dataset == "goo" else "test")
        valid = {
            "gf": ("test",),
            "vat": ("test",),
            "childplay": ("val", "test"),
            "goo": ("val", "testdense", "testsparse"),
        }
        if split not in valid[args.dataset]:
            raise ValueError(f"Invalid split for {args.dataset}")
    return GazeData(args.dataset, args.data, split, model.side, training, clip, args.allow_partial), split


def device_batch(x, device):
    return {k: v.to(device, non_blocking=True) for k, v in x.items()}


def frames(data, args):
    loader = DataLoader(data, batch_size=1, num_workers=args.workers)
    previous = None
    for i, (x, y) in enumerate(loader):
        r = data.rows[i]
        yield r, device_batch(x, args.device), y, follows(previous, r)
        previous = r


def autocast(args):
    return torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=args.bf16)


def report(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(values, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
