import ast
import csv
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import normalize, to_tensor

VIDEO = ("vat", "childplay")
GOO_PROTOCOL = "goo_gt_boxes_area_v2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def gazefollow(root, split):
    path = root / f"{split}_preprocessed.json"
    if path.exists():
        for item in read_json(path):
            for h in item["heads"]:
                points = [
                    (x, y) for x, y in zip(h["gazex_norm"], h["gazey_norm"]) if 0 <= x <= 1 and 0 <= y <= 1
                ]
                if points and h.get("inout", 1) == 1:
                    yield dict(
                        path=item["path"],
                        head=h["bbox_norm"],
                        points=points,
                        eye=[h["eyex_norm"][0], h["eyey_norm"][0]],
                    )
        return
    groups = {}
    use_test2 = (root / "test2").is_dir()
    path = root / "gazefollow_extended" / f"{split}_annotations_release.txt"
    with path.open(encoding="utf-8-sig") as f:
        for line in csv.reader(f):
            if not line or (split == "train" and int(float(line[14])) != 1):
                continue
            image = line[0] if use_test2 else line[0].replace("test2/", "test/")
            ex, ey, gx, gy, *head = map(float, line[6:14])
            if 0 <= gx <= 1 and 0 <= gy <= 1:
                key = (image, ex) if split == "test" else (image, line[1], ex, ey)
                row = groups.setdefault(
                    key, dict(path=image, head=head, box_pixels=True, eye=[ex, ey], points=[])
                )
                row["points"].append([gx, gy])
    yield from groups.values()


def vat(root, split):
    folder = root / "annotations" / split
    for path in sorted(folder.glob("*/*/*.txt")):
        relative = path.relative_to(folder)
        with path.open(encoding="utf-8-sig") as f:
            for line in csv.reader(f):
                if not line:
                    continue
                name = line[0].strip()
                x1, y1, x2, y2, x, y = map(float, line[1:7])
                yield dict(
                    path=(Path("images") / relative.parent / name).as_posix(),
                    track=relative.as_posix(),
                    frame=int(Path(name).stem),
                    head=[x1, y1, x2, y2],
                    box_pixels=True,
                    point_pixels=True,
                    points=[[x, y]] if min(x, y) >= 0 else [],
                )


def childplay(root, split, allow_partial):
    tag = "hiro" if (root / f"{split}_hiro.json").exists() else "roger"
    report = read_json(root / f"{tag}_preparation_report.json")
    if not report["splits"][split]["complete"] and not allow_partial:
        raise ValueError(f"Incomplete ChildPlay {split}. Use --allow-partial for a subset.")
    rows = read_json(root / f"{split}_{tag}.json")
    for r in sorted(rows, key=lambda v: (v["clip"], v["person_id"], v["frame"])):
        yield dict(
            path=r["path"],
            head=r["bbox"],
            points=[r["gaze"]] if r["inout"] else [],
            track=f"{r['clip']}/{r['person_id']}",
            frame=r["frame"],
        )


def goo_boxes(boxes, labels):
    area = (boxes[:, 2:] - boxes[:, :2]).clip(min=0).prod(1)
    order = np.argsort(-area[:-1], kind="stable")
    boxes = (boxes / [640, 480, 640, 480]).clip(0, 1)
    return [
        dict(source_index=int(i), box_normalized=boxes[i].tolist(), class_id=int(labels[i]))
        for i in order
        if area[i] > 0
    ][:10]


def goo(root, split):
    import pyarrow.parquet as pq

    columns = ["image", "split", "bboxes", "labels", "hx", "hy", "gaze_cx", "gaze_cy"]
    for shard in sorted((root / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=8, columns=columns):
            for r in batch.to_pylist():
                if r["split"] != split:
                    continue
                boxes = np.asarray(ast.literal_eval(r["bboxes"]), dtype=float)
                head = (boxes[-1] / [640, 480, 640, 480]).clip(0, 1)
                yield dict(
                    path=Path(r["image"]["path"]).name,
                    jpeg=r["image"]["bytes"],
                    head=head.tolist(),
                    eye=[r["hx"] / 640, r["hy"] / 480],
                    prompts=goo_boxes(boxes, ast.literal_eval(r["labels"])),
                    split=split,
                    points=[[r["gaze_cx"] / 640, r["gaze_cy"] / 480]],
                )


def records(name, root, split, allow_partial=False):
    if name == "gf":
        return gazefollow(root, split)
    if name == "vat":
        return vat(root, split)
    if name == "childplay":
        return childplay(root, split, allow_partial)
    if name == "goo":
        return goo(root, split)
    raise ValueError(name)


def open_rgb(root, row):
    source = io.BytesIO(row["jpeg"]) if "jpeg" in row else root / row["path"]
    with Image.open(source) as im:
        return im.convert("RGB")


def cache_files(folder, path):
    file = (folder / path).with_suffix(".npz")
    return file, file.with_name(file.stem + "_meta.json")


def candidates(folder, row, count=10):
    file, desc = cache_files(folder, row["path"])
    meta = read_json(desc)
    objs = meta["objects"]
    if "prompts" in row:
        ids = [o["source_index"] for o in row["prompts"]]
        if (
            meta.get("protocol") != GOO_PROTOCOL
            or meta["split"] != row["split"]
            or [o.get("source_index") for o in objs] != ids
            or any(
                not np.allclose(a["box_normalized"], b["box_normalized"])
                for a, b in zip(objs, row["prompts"])
            )
        ):
            raise ValueError(f"Incorrect GOO candidate cache: {desc}")
    with np.load(file, allow_pickle=False) as data:
        masks = torch.from_numpy(data["masks"]).bool()
    if masks.ndim != 3 or len(masks) != len(objs):
        raise ValueError(f"Mask and box counts disagree: {file}")
    padded = torch.zeros(count, *masks.shape[-2:], dtype=torch.bool)
    boxes, confidence = torch.zeros(count, 4), torch.zeros(count)
    classes = torch.full((count,), 80, dtype=torch.long)
    for i, o in enumerate(objs[:count]):
        padded[i] = masks[i]
        boxes[i] = torch.tensor(o["box_normalized"]).clamp(0, 1)
        confidence[i] = 1.0 if "prompts" in row else o.get("confidence", 1.0)
        classes[i] = o["class_id"]
    area = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(1)
    valid = (area >= 0.001) & (padded.sum((-2, -1)) >= 8)
    return dict(masks=padded, boxes=boxes, classes=classes, confidence=confidence, valid=valid)


def inputs(image, head, eye, objects, side):
    image = to_tensor(image.resize((side, side), Image.Resampling.BILINEAR))
    image = normalize(image, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return dict(images=image, head=head, eye=eye, **objects)


def follows(old, row):
    return (
        old is not None
        and "track" in row
        and old["track"] == row["track"]
        and old["frame"] + 1 == row["frame"]
    )


class GazeData(Dataset):
    def __init__(self, name, root, split, side=704, training=False, clip=1, allow_partial=False):
        self.root, self.side, self.training = root, side, training
        self.folder = root / ("masks_v2" if name == "goo" else "masks")
        self.rows = list(records(name, root, split, allow_partial))
        self.skipped = 0
        if name == "goo":
            failed = self.folder / "failed_images.json"
            missing = set(read_json(failed)) if failed.exists() else set()
            missing = {p for p in missing if not all(f.is_file() for f in cache_files(self.folder, p))}
            rows = [r for r in self.rows if r["path"] not in missing]
            self.skipped = len(self.rows) - len(rows)
            if self.skipped and not allow_partial:
                raise ValueError(
                    f"{self.skipped} failed GOO images in {split}. Use --allow-partial for a subset."
                )
            self.rows = rows
        self.clips = []
        for i, row in enumerate(self.rows):
            if i and follows(self.rows[i - 1], row) and len(self.clips[-1]) < clip:
                self.clips[-1].append(i)
            else:
                self.clips.append([i])
        if not self.clips:
            raise ValueError(f"Empty {name}/{split} under {root}")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        flip = self.training and random.random() < 0.5
        frames = [self.frame(i, flip) for i in self.clips[index]]
        return frames if self.training else frames[0]

    def frame(self, i, flip):
        r = self.rows[i]
        image = open_rgb(self.root, r)
        obj = candidates(self.folder, r)
        size = torch.tensor(image.size)
        head = torch.tensor(r["head"], dtype=torch.float32)
        if r.get("box_pixels"):
            head /= size.repeat(2)
        head.clamp_(0, 1)
        eye = (head[:2] + head[2:]) / 2
        if "eye" in r:
            eye = torch.tensor(r["eye"], dtype=torch.float32)
        elif r.get("point_pixels"):
            eye[1] = 0.6 * head[1] + 0.4 * head[3]
        points = torch.tensor(r["points"], dtype=torch.float32).reshape(-1, 2)
        if r.get("point_pixels"):
            points /= size
        points.clamp_(0, 1)
        if flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            eye[0] = 1 - eye[0]
            head[[0, 2]] = 1 - head[[2, 0]]
            points[:, 0] = 1 - points[:, 0]
            obj["boxes"][:, [0, 2]] = 1 - obj["boxes"][:, [2, 0]]
            obj["masks"] = obj["masks"].flip(-1)
        x = inputs(image, head, eye, obj, self.side)
        y = dict(
            inside=torch.tensor(bool(len(points))), gaze=points.mean(0) if len(points) else torch.zeros(2)
        )
        if not self.training:
            y.update(size=size, points=points)
        return x, y
