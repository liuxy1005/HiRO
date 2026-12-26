import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from hiro.data import GOO_PROTOCOL, cache_files, open_rgb, records


class Proposals:
    def __init__(self, detector, sam, config, device):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.device = device
        self.detector = None
        if detector:
            from ultralytics import YOLO

            self.detector = YOLO(str(detector))
        self.sam = SAM2ImagePredictor(build_sam2(config, str(sam), device=device))

    @torch.inference_mode()
    def __call__(self, image, prompts=None):
        if prompts is None:
            result = self.detector.predict(
                image, conf=0.30, iou=0.45, max_det=10, device=self.device, verbose=False
            )[0]
            prompts = [
                dict(box_normalized=b.xyxyn[0].tolist(), confidence=b.conf.item(), class_id=int(b.cls.item()))
                for b in result.boxes
            ]
        masks = np.zeros((len(prompts), 512, 512), dtype=np.uint8)
        if prompts:
            self.sam.set_image(np.array(image))
            for i, obj in enumerate(prompts):
                box = np.asarray(obj["box_normalized"], dtype=np.float32) * (image.size * 2)
                candidates, scores, _ = self.sam.predict(box=box, multimask_output=True)
                best = Image.fromarray(candidates[scores.argmax()].astype(np.uint8))
                masks[i] = np.asarray(best.resize((512, 512), Image.Resampling.NEAREST))
        return masks, prompts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["gf", "vat", "childplay", "goo"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--sam", type=Path, required=True)
    p.add_argument("--config", default="configs/sam2/sam2_hiera_l.yaml")
    p.add_argument("--detector", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    goo = args.dataset == "goo"
    if not goo and not args.detector:
        p.error("Pass --detector for GazeFollow, VAT and ChildPlay")
    folder = args.data / ("masks_v2" if goo else "masks")
    generator = Proposals(None if goo else args.detector, args.sam, args.config, args.device)
    seen = set()
    for r in tqdm(records(args.dataset, args.data, args.split, args.allow_partial)):
        if r["path"] in seen:
            continue
        seen.add(r["path"])
        file, desc = cache_files(folder, r["path"])
        if file.exists() and desc.exists() and not args.overwrite:
            continue
        masks, obj = generator(open_rgb(args.data, r), r.get("prompts"))
        meta = dict(objects=obj, split=args.split, image_id=file.stem)
        if goo:
            meta["protocol"] = GOO_PROTOCOL
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, masks=masks)
        desc.write_text(json.dumps(meta), encoding="utf-8")
    if not seen:
        raise ValueError("No samples in the requested split")


if __name__ == "__main__":
    main()
