"""Extract local ChildPlay videos using the dataset's original frame convention."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

SPECIAL = {
    "smwfiZd8HLc_7508-8408-downsampled",
    "smwfiZd8HLc_10346-12974-downsampled",
    "smwfiZd8HLc_16176-16586-downsampled",
    "smwfiZd8HLc_20322-20668-downsampled",
    "31lG75MDwSA_2857-2928",
    "31lG75MDwSA_3180-3306",
    "31lG75MDwSA_4686-4764",
    "EuYseDl2jm8_1869-2033",
    "EuYseDl2jm8_3680-3791",
}


def frame_indices(clip, relative_frame):
    video, interval = clip.rsplit("_", 1)
    start = int(interval.split("-")[0])
    down = "downsampled" in interval
    # The official extractor skips the first read for 60fps clips, but names
    # output JPEGs consecutively. Special clips preserve its historical lag.
    source_zero = start - 1 - int(clip in SPECIAL) + (relative_frame - 1) * (2 if down else 1) + int(down)
    return video, start + relative_frame - 1, source_zero


def process_clip(root, meta):
    clip, split = meta["clip"], meta["split"]
    ann = root / "annotations" / split / (clip + ".csv")
    rows = list(csv.DictReader(ann.open(encoding="utf-8")))
    stats = Counter(annotation_rows=len(rows))
    selected = []
    count = int(meta["frame_count"])
    for row in rows:
        if row["gaze_class"] not in ("inside_visible", "outside_frame"):
            stats["excluded_gaze_class"] += 1
        elif row["gaze_class"] == "inside_visible" and (float(row["gaze_x"]) < 0 or float(row["gaze_y"]) < 0):
            stats["invalid_gaze"] += 1
        elif not 1 <= int(row["frame"]) <= count:
            stats["invalid_frame"] += 1
        else:
            selected.append(row)
    folder = root / "images" / clip
    folder.mkdir(parents=True, exist_ok=True)
    dims = {}
    needed = sorted({int(r["frame"]) for r in selected})
    missing = []
    for frame in needed:
        video, label, _ = frame_indices(clip, frame)
        path = folder / f"{video}_{label}.jpg"
        if path.exists():
            image = cv2.imread(str(path))
            if image is not None:
                dims[frame] = image.shape[:2]
                continue
        missing.append(frame)
    source = root / "videos" / (meta["video_id"] + ".mp4")
    if missing and source.exists():
        cap = cv2.VideoCapture(str(source))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_indices(clip, missing[0])[2])
        position = frame_indices(clip, missing[0])[2]
        for frame in missing:
            video, label, index = frame_indices(clip, frame)
            while position < index:
                if not cap.grab():
                    break
                position += 1
            ok, image = cap.read()
            position += 1
            if not ok:
                stats["decode_failed_frames"] += 1
                continue
            path = folder / f"{video}_{label}.jpg"
            if not cv2.imwrite(str(path), image):
                raise IOError(f"Cannot write {path}")
            dims[frame] = image.shape[:2]
            stats["extracted_frames"] += 1
        cap.release()
    result = []
    for row in selected:
        frame = int(row["frame"])
        if frame not in dims:
            stats["missing_image_rows"] += 1
            continue
        h, w = dims[frame]
        x, y, bw, bh = (float(row[k]) for k in ("bbox_x", "bbox_y", "bbox_width", "bbox_height"))
        box = [max(0.0, min(1.0, v)) for v in (x / w, y / h, (x + bw) / w, (y + bh) / h)]
        if box[2] <= box[0] or box[3] <= box[1]:
            stats["invalid_bbox"] += 1
            continue
        inside = int(row["gaze_class"] == "inside_visible")
        gaze = (
            [max(1.0, min(float(row["gaze_x"]), w - 1)) / w, max(1.0, min(float(row["gaze_y"]), h - 1)) / h]
            if inside
            else [-1.0, -1.0]
        )
        video, label, _ = frame_indices(clip, frame)
        result.append(
            dict(
                path=f"images/{clip}/{video}_{label}.jpg",
                clip=clip,
                video_id=video,
                frame=frame,
                person_id=int(row["person_id"]),
                bbox=box,
                gaze=gaze,
                inout=inside,
                is_child=int(row["is_child"]),
                width=w,
                height=h,
            )
        )
        stats["inside" if inside else "outside"] += 1
    stats["available_rows"] = len(result)
    return split, clip, result, dict(stats), None if source.exists() else meta["video_id"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    cv2.setNumThreads(1)
    metadata = list(csv.DictReader((args.data / "clips.csv").open()))
    data = {s: [] for s in ("train", "val", "test")}
    report = dict(
        frame_convention="official consecutive JPEG names, including downsampling and SPECIAL_CLIPS lag",
        eye_position="head bbox center",
        clips={},
        splits={},
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (split, clip, rows, stats, missing) in enumerate(
            pool.map(lambda m: process_clip(args.data, m), metadata)
        ):
            data[split].extend(rows)
            report["clips"][clip] = dict(split=split, stats=stats, missing_video=missing)
            print(f"{i + 1}/{len(metadata)} {split} {clip}: {stats}", flush=True)
    videos = {}
    for split, rows in data.items():
        rows.sort(key=lambda r: (r["clip"], r["frame"], r["person_id"]))
        videos[split] = {r["video_id"] for r in rows}
        entries = [v for v in report["clips"].values() if v["split"] == split]
        totals = Counter()
        for entry in entries:
            totals.update(entry["stats"])
        report["splits"][split] = dict(totals)
        report["splits"][split]["missing_videos"] = sorted(
            {v["missing_video"] for v in entries if v["missing_video"]}
        )
        report["splits"][split]["complete"] = (
            not totals["missing_image_rows"] and not totals["decode_failed_frames"]
        )
        (args.data / f"{split}_hiro.json").write_text(json.dumps(rows), encoding="utf-8")
    report["video_overlap"] = {
        f"{a}/{b}": sorted(videos[a] & videos[b])
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
    }
    (args.data / "hiro_preparation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["splits"], indent=2), flush=True)
    if any(report["video_overlap"].values()):
        raise ValueError("Video overlap between splits. Inspect the preparation report.")


if __name__ == "__main__":
    main()
