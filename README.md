# HiRO: Reliable Hierarchical Reasoning for Object-Centric Gaze Target Estimation

##### If you find HiRO useful, please give us a star ⭐ on GitHub!

HiRO predicts where a person is looking in an image or video. It returns a gaze point, a heatmap, and a score indicating whether the person is looking inside the frame.

## News

- **[2026.12]** 🔥 Added a common training and evaluation pipeline for GazeFollow, VideoAttentionTarget, ChildPlay, and GOO-Real.
- **[2026.09]** Our earlier work, [MOGER](https://eccv.ecva.net/virtual/2026/poster/3804), appeared at ECCV 2026.

## Datasets

Download the dataset you want to use and place it under `data/`.

- **GazeFollow** (`gf`) contains images with head boxes, eye positions, and gaze points. We use the extended annotations.\
  [Download images and annotations](https://www.dropbox.com/s/3ejt9pm57ht2ed4/gazefollow_extended.zip?dl=0)
- **VideoAttentionTarget** (`vat`) tracks where people look across video frames, including when they look outside the frame.\
  [Download images and annotations](https://www.dropbox.com/s/8ep3y1hd74wdjy5/videoattentiontarget.zip?dl=0)
- **ChildPlay** (`childplay`) contains 401 clips of children playing and interacting with adults.\
  [Get the dataset](https://www.idiap.ch/en/dataset/childplay-gaze/)
- **GOO-Real** (`goo`) pairs gaze points with annotated objects in retail scenes. We use the v3 Parquet files.\
  [Download from Hugging Face](https://huggingface.co/datasets/markytools/goorealv3)

```text
data/
├── gf/          # train/, test/ or test2/, gazefollow_extended/*_annotations_release.txt
├── vat/         # images/, annotations/
├── childplay/   # clips.csv, videos/, annotations/
└── goo/         # data/*.parquet
```

## Installation

1. **Create a Python 3.11 environment.** Run these commands from the HiRO project root.

   ```bash
   conda create -n hiro python=3.11 -y
   conda activate hiro
   python -m pip install -r requirements.txt
   python -m unittest discover -s tests -v
   ```

   The tests run on CPU without datasets or pretrained weights.

2. **Set up the backbone.** Download the [DINOv3 ViT-L/16 (LVD-1689M) weights](https://github.com/facebookresearch/dinov3) and save them as `weights/dinov3.pth`.

   ```bash
   git clone https://github.com/facebookresearch/dinov3.git external/dinov3
   ```

3. **Set up mask generation.** Skip this step if you already have cached masks.

   ```bash
   git clone https://github.com/facebookresearch/sam2.git external/sam2
   python -m pip install -e external/sam2
   ```

   Save [SAM 2 Hiera-L](https://github.com/facebookresearch/sam2#sam-2-checkpoints) as `weights/sam2_hiera_large.pt` and [YOLO11x](https://docs.ultralytics.com/models/yolo11/) as `weights/yolo11x.pt`. GOO-Real uses the supplied object boxes, so you can skip YOLO for that dataset.

## Usage

The Bash commands below use GazeFollow. If you have a HiRO checkpoint, prepare only the test split, skip training, and update `--checkpoint` in steps 3 and 4.

### 1. Prepare object masks

```bash
python prepare.py gf --data data/gf --split train \
  --detector weights/yolo11x.pt --sam weights/sam2_hiera_large.pt
python prepare.py gf --data data/gf --split test \
  --detector weights/yolo11x.pt --sam weights/sam2_hiera_large.pt
```

`prepare.py` uses CUDA by default. Add `--device cpu` to run on CPU. Existing masks in `data/gf/masks/` are skipped unless you pass `--overwrite`.

### 2. Train

```bash
python train.py gf --data data/gf \
  --repo external/dinov3 --weights weights/dinov3.pth --scratch --out runs/gf
```

Use an empty directory for `--out`. The default run writes `config.json`, `epochs.jsonl`, and eight checkpoints to `runs/gf/`. Use one of these flags for initialization.

- `--scratch` trains new HiRO layers on top of the frozen backbone.
- `--spatial-init weights/spatial.pt` loads compatible pretrained spatial layers.
- `--init runs/gf/epoch_08.pt` starts a new run from a HiRO checkpoint with the same backbone.

### 3. Evaluate

```bash
python evaluate.py gf --data data/gf \
  --repo external/dinov3 --weights weights/dinov3.pth \
  --checkpoint runs/gf/epoch_08.pt --out runs/eval-gf
```

Look in `runs/eval-gf/` for the overall scores in `metrics.json` and individual predictions in `predictions.jsonl`. `--weights` loads the frozen backbone and `--checkpoint` loads the trained HiRO layers.

### 4. Predict on one image

Choose an image with cached masks. Replace the example coordinates with the person's head box (`x1 y1 x2 y2`) and eye position (`x y`), normalized to the range 0–1. Point `--masks` to the folder containing the matching `.npz` and `_meta.json` files.

```bash
python predict.py --image data/gf/test/00000000/00000001.jpg \
  --masks data/gf/masks/test/00000000 \
  --head 0.206 0.520 0.296 0.672 --eye 0.258 0.607 \
  --repo external/dinov3 --weights weights/dinov3.pth \
  --checkpoint runs/gf/epoch_08.pt --out runs/demo
```

Open **`runs/demo/overlay.png`** to see the prediction. The same folder contains the gaze coordinates in `prediction.json` and the heatmap in `distribution.npy`.

### Other datasets

- **VideoAttentionTarget** — Replace `gf` with `vat` and `data/gf` with `data/vat`. To start from the image model, replace `--scratch` with `--init runs/gf/epoch_08.pt` and use `--out runs/vat`.
- **ChildPlay** — Run `python prepare_childplay.py --data data/childplay` before generating masks. Use `childplay` with the `train`, `val`, or `test` split.
- **GOO-Real** — Omit `--detector` during mask generation. Prepare `oneshot` for training and evaluate `testdense` and `testsparse` separately with `--split`. Masks are stored in `data/goo/masks_v2/`.
