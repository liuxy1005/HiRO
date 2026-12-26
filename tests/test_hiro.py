import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from torch import nn

from hiro import HiRO
from hiro.data import follows
from hiro.loss import object_target, objective, transition
from hiro.metrics import peak, point_auc
from hiro.model import conditional_maps, fuse
from hiro.run import initialize, state
from hiro.temporal import associate


class Tiny(nn.Module):
    channels = (3, 3, 3)
    name = "tiny"

    def forward(self, x):
        return (F.avg_pool2d(x, 16),) * 3


def example():
    masks = torch.zeros(2, 3, 32, 32, dtype=torch.bool)
    masks[0, 0, :16, :16] = True
    masks[0, 1, 4:12, 4:12] = True
    boxes = torch.zeros(2, 3, 4)
    boxes[0, 0, 2:] = 0.5
    boxes[0, 1] = torch.tensor([0.125, 0.125, 0.375, 0.375])
    return dict(
        images=torch.randn(2, 3, 64, 64),
        head=torch.tensor([[0.1, 0.2, 0.4, 0.5]] * 2),
        eye=torch.full((2, 2), 0.25),
        masks=masks,
        boxes=boxes,
        classes=torch.zeros(2, 3, dtype=torch.long),
        confidence=torch.ones(2, 3),
        valid=masks.any((-2, -1)),
    )


class HiROTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_rows(self):
        x = example()
        y = dict(gaze=x["eye"] + 0.025, inside=torch.tensor([True, False]))
        for row in range(11):
            with self.subTest(row=row):
                model = HiRO(Tiny(), 64, 16, 3, row)
                out = model(**x)
                self.assertEqual(out["state"] is not None, row >= 8)
                torch.testing.assert_close(out["distribution"].sum((-1, -2)), torch.ones(2))
                torch.testing.assert_close(out["distribution"][1], out["scene"][1])
                if row:
                    torch.testing.assert_close(out["probs"][1], torch.tensor([0.0, 0.0, 0.0, 1.0]))
                    self.assertEqual(out["quality"][0, 1].item(), 0.5)
                    self.assertEqual(out["probs"][0, 2].item(), 0.0)
                loss, previous = objective(out, x, y, None, row, True)
                if row >= 8:
                    nxt = model(**x, state=out["state"])
                    loss = loss + objective(nxt, x, y, previous, row, True)[0]
                loss.backward()
                self.assertTrue(loss.isfinite())
                self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()))
                self.assertIsNotNone(model.fusion.rgb_fusion.weight.grad)

    def test_labels(self):
        x = example()
        labels = object_target(x["masks"], x["valid"], x["eye"])
        self.assertEqual(labels.tolist(), [1, 3])
        last = (torch.tensor([True, True]), x["eye"], labels)
        now = (last[0], x["eye"] + torch.tensor([[0.13, 0.0], [0.11, 0.0]]), labels)
        self.assertEqual(transition(last, now, torch.arange(4).repeat(2, 1)).tolist(), [True, False])

    def test_matching_and_reset(self):
        x = example()
        boxes, valid = x["boxes"], x["valid"]
        links = associate(boxes[:, [1, 0, 2]], valid, boxes, valid)
        self.assertEqual(links.tolist(), [[1, 0, -1], [-1, -1, -1]])
        last = dict(frame=1, track="a")
        self.assertTrue(follows(last, dict(frame=2, track="a")))
        self.assertFalse(follows(last, dict(frame=2, track="b")))
        self.assertFalse(follows(last, dict(frame=3, track="a")))

    def test_empty_support(self):
        scene = torch.tensor([[[0.2, 0.1], [0.3, 0.4]]])
        q = conditional_maps(torch.randn(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), scene)
        p = fuse(torch.tensor([[0.9, 0.1]]), q, scene, torch.ones(1), 0.2)
        torch.testing.assert_close(p, scene)
        torch.testing.assert_close(peak(p), torch.tensor([[0.5, 0.5]]))
        self.assertEqual(point_auc(p[0], peak(p), torch.tensor([2, 2])), 1.0)

    def test_checkpoint(self):
        model = HiRO(Tiny(), 64, 16, 3)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(dict(format="hiro-v1", model=state(model), encoder="tiny"), path)
            copy = HiRO(Tiny(), 64, 16, 3)
            initialize(copy, path, False)
            torch.testing.assert_close(state(copy), state(model))


if __name__ == "__main__":
    unittest.main()
