import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from analyze import degrade, identify
from benchmark import Timer
from PIL import Image
from test_hiro import Tiny, example
from torch.utils.data import DataLoader
from train import train_epoch

from hiro import HiRO
from hiro.data import GazeData, goo_boxes
from hiro.metrics import aggregate
from hiro.run import state


class PipelineTests(unittest.TestCase):
    def test_candidates(self):
        boxes = np.array([[0, 0, 100, 100], [20, 30, 120, 130], [0, 0, 640, 480]])
        self.assertEqual([v["source_index"] for v in goo_boxes(boxes, [1, 2, 3])], [0, 1])
        x = example()
        x["masks"][0, 1] = False
        x["masks"][0, 1, 16:, 16:] = True
        x["boxes"][0, 1] = torch.tensor([0.5, 0.5, 1.0, 1.0])
        _, target = identify(x, torch.tensor([[0.2, 0.1], [0.3, 0.2]]))
        self.assertEqual(target, 0)
        self.assertEqual(int(degrade(x, target, 0.25)["masks"][0, 0].sum()), 64)
        self.assertFalse(degrade(x, target, 0)["valid"][0, 0])
        self.assertTrue(x["valid"][0, 0])

    def test_video_step(self):
        torch.set_num_threads(2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "annotations/train/show/clip"
            folder.mkdir(parents=True)
            lines = ["1.jpg,0,0,10,10,5,5", "2.jpg,0,0,10,10,-1,-1"]
            (folder / "observer.txt").write_text("\n".join(lines), encoding="utf-8")
            masks = root / "masks/images/show/clip"
            images = root / "images/show/clip"
            for d in (masks, images):
                d.mkdir(parents=True)
            meta = dict(objects=[dict(box_normalized=[0, 0, 1, 1], class_id=0, confidence=0.8)])
            for i in (1, 2):
                Image.new("RGB", (32, 32)).save(images / f"{i}.jpg")
                np.savez(masks / f"{i}.npz", masks=np.ones((1, 32, 32), np.uint8))
                (masks / f"{i}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            data = GazeData("vat", root, "train", side=64, training=True, clip=2)
            self.assertEqual(data.clips, [[0, 1]])
            args = SimpleNamespace(
                batch=2, dataset="vat", device="cpu", bf16=False, alpha=0.5, beta=0.5, lambda_o=0.2, ema=0.999
            )
            model = HiRO(Tiny(), side=64, output=16)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
            ema = {k: v.clone() for k, v in state(model).items()}
            loss = train_epoch(model, DataLoader(data), optimizer, ema, args)
            self.assertTrue(np.isfinite(loss))
            timer = Timer("cpu")
            handles = timer.attach(model)
            with torch.no_grad():
                timer.mark("start")
                model.eval()(**next(iter(DataLoader(data)))[0][0])
                values = timer.finish()
            self.assertEqual(
                set(values),
                {"encoding", "backbone", "relations", "temporal", "reliability", "localization", "fusion"},
            )
            for h in handles:
                h.remove()

    def test_inout(self):
        rows = [dict(inside=True, auc=0.8, l2=0.12, inout=0.8), dict(inside=False, inout=0.1)]
        metrics = aggregate("vat", rows)
        self.assertEqual(metrics["in_frame"], 1)
        self.assertEqual(metrics["ap"], 1.0)
        self.assertEqual(metrics["l2"], 0.12)
