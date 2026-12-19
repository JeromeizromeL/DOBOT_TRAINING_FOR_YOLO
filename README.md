# YOLO object detection for a Dobot workbench

Prepare labeled camera frames for an object detector. The command-line tool checks each image and bounding box before copying samples into a reproducible training and validation split. It runs offline and sends no commands to a robot.

![Demo frame with a red block labeled ID 0 and a blue block labeled ID 1. Outlines mark the boxes and crosshairs mark their centers.](docs/labels.png)

Each outline comes from a row in `labels/bench_02.txt`. The first row reads `0 0.231250 0.491667 0.15 0.2`. ID 0 refers to the red block. Multiply the center and size values by the 320 × 240 frame dimensions to locate its center at (74, 118) pixels and recover the 48 × 48 pixel box.

## Try the complete workflow

Use Python 3.10+ in the repository directory.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset.py demo data/example
python dataset.py check data/example
python dataset.py preview data/example bench_02.png data/preview.png
python dataset.py prepare data/example data/ready --val 0.2 --seed 42
python -m unittest -v
```

The demo draws 12 labeled scenes with red and blue blocks. The resulting `data/ready/dataset.yaml` points to 10 training images and 2 validation images. Both `demo` and `prepare` require a new output directory so you can compare several splits without overwriting files. The YAML uses an absolute path. Update its `path` field if you move the dataset.

The `preview` command exports a new PNG without modifying the image or annotations. It shows all boxes with their class IDs, plus coordinates for the first three annotations in file order. To inspect another frame, change the filename and choose a fresh PNG path.

## Prepare your own images

Create a source folder like this, using flat directories and matching file stems.

```text
data/bench/
├── classes.txt
├── images/
│   ├── frame_001.jpg
│   └── frame_002.png
└── labels/
    ├── frame_001.txt
    └── frame_002.txt
```

List one distinct class name per line of `classes.txt`. The first line has ID 0. Each object gets a row in its label file with five space-separated values.

```text
0 0.50 0.25 0.20 0.10
```

This example puts the center halfway across and a quarter of the way down the image. The box covers 20% of the image width and 10% of its height. Use an empty label file for an intentionally empty scene.

```sh
python dataset.py check data/bench
python dataset.py prepare data/bench data/bench-split --val 0.2 --seed 42
```

The tool rejects unreadable images, repeated pixels across images, orphan or missing labels, invalid class IDs, duplicate boxes and out-of-frame boxes. The split ranks filenames by a seeded hash and reserves at least one image for each set. It requires training examples of all classes and at least one labeled validation object.

For video captures, remove near-duplicate frames and keep entire recording sessions apart for a final independent evaluation. The file-based split cannot detect consecutive views of the same scene. Collect real examples under different lighting, camera angles and backgrounds before evaluating performance.

## Optional training

After preparing real camera data, install Ultralytics and start a small training run. The first run may download pretrained weights.

```sh
python -m pip install ultralytics
yolo detect train data=data/bench-split/dataset.yaml model=yolov8n.pt epochs=30 imgsz=640
```

Review validation metrics and sample predictions before using a detector. The synthetic demo checks file handling only. No trained weights or hardware integration are included.
