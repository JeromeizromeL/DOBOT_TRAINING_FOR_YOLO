"""Prepare a flat collection of YOLO detection labels for a Dobot bench camera."""

import argparse
import hashlib
import math
import shutil
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from preview import render


def make_demo(root):
    """Draw two colored blocks in different positions with matching annotations."""
    root.mkdir(parents=True)
    (root / "images").mkdir()
    (root / "labels").mkdir()
    (root / "classes.txt").write_text("red_block\nblue_block\n", encoding="utf-8")
    for index in range(12):
        image = Image.new("RGB", (320, 240), "#e2ded5")
        canvas = ImageDraw.Draw(image)
        rows = []
        for category, color in enumerate(("#c22f2f", "#245ac6")):
            x = 12 + 160 * ((category + index) % 2) + (index * 19) % 84
            y = 20 + (index * 37 + category * 73) % 148
            canvas.rectangle((x, y, x + 47, y + 47), fill=color)
            rows.append(f"{category} {(x+24)/320:.6f} {(y+24)/240:.6f} 0.15 0.2\n")
        image.save(root / "images" / f"bench_{index:02}.png")
        (root / "labels" / f"bench_{index:02}.txt").write_text(
            "".join(rows), encoding="utf-8"
        )


def check_row(row, class_count):
    fields = row.split()
    if len(fields) != 5:
        raise ValueError("expected class_id x_center y_center width height")
    if not fields[0].isdecimal() or int(fields[0]) >= class_count:
        raise ValueError("unknown class ID")
    x, y, width, height = map(float, fields[1:])
    for center, size in ((x, width), (y, height)):
        # A box on the edge may round just outside it at six decimal places.
        if not (0 <= center <= 1 and 0 < size <= 1):
            raise ValueError("expected normalized coordinates and positive dimensions")
        if center - size / 2 < -1e-6 or center + size / 2 > 1 + 1e-6:
            raise ValueError("box extends outside the image")
    return int(fields[0]), x, y, width, height


def read_boxes(label, names):
    boxes = {}
    for number, row in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not row.strip():
            continue
        try:
            box = check_row(row, len(names))
            if box in boxes:
                raise ValueError("duplicate box")
        except ValueError as exc:
            raise ValueError(f"{label}:{number}: {exc}") from exc
        boxes[box] = None
    return list(boxes)


def validate(root):
    names = (root / "classes.txt").read_text(encoding="utf-8").splitlines()
    names = [name.strip() for name in names]
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("classes.txt must contain distinct, non-empty names")

    samples, stems, seen_images = [], set(), {}
    for path in sorted((root / "images").iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not path.is_file():
            raise ValueError(f"{path}: expected a JPEG or PNG file")
        if path.stem in stems:
            raise ValueError(f"{path}: repeated image stem")
        stems.add(path.stem)
        with Image.open(path, formats=("JPEG", "PNG")) as image:
            rgb = image.convert("RGB")
            key = (rgb.size, hashlib.sha256(rgb.tobytes()).digest())
        if key in seen_images:
            raise ValueError(f"{path}: same pixels as {seen_images[key]}")
        seen_images[key] = path

        label = root / "labels" / (path.stem + ".txt")
        if not label.is_file():
            raise ValueError(f"{label}: missing label (use an empty file for background)")
        boxes = read_boxes(label, names)
        samples.append((path, label, {box[0] for box in boxes}))

    for label in (root / "labels").iterdir():
        if label.suffix != ".txt" or label.stem not in stems:
            raise ValueError(f"{label}: unexpected or unmatched label")
    if len(samples) < 2:
        raise ValueError("need at least two images for train and validation")
    if not any(classes for _, _, classes in samples):
        raise ValueError("no objects labeled")
    return names, samples


def guard_output(source, output):
    for directory in ("images", "labels"):
        if output.resolve().is_relative_to((source / directory).resolve()):
            raise ValueError("output would modify the source data")


def preview(source, filename, output):
    if output.suffix.lower() != ".png":
        raise ValueError("choose a .png preview file")
    guard_output(source, output)
    names, samples = validate(source)
    for image, label, _ in samples:
        if image.name == filename:
            with Image.open(image) as frame:
                report = render(frame.convert("RGB"), filename, names, read_boxes(label, names))
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as stream:
                report.save(stream, format="PNG")
            return
    raise ValueError(f"no such sample in images/: {filename}")


def prepare(source, output, fraction=0.2, seed=42):
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1, exclusive")
    names, samples = validate(source)
    # Stable ordering by file name and seed, independent of directory order.
    samples.sort(key=lambda pair: hashlib.sha256(f"{seed}:{pair[0].name}".encode()).digest())
    count = max(1, min(len(samples) - 1, math.floor(len(samples) * fraction + 0.5)))
    splits = {"val": samples[:count], "train": samples[count:]}
    train_classes = set().union(*(classes for _, _, classes in splits["train"]))
    missing = [name for i, name in enumerate(names) if i not in train_classes]
    if missing:
        raise ValueError(f"no training examples for {missing}. Add samples or change --seed")
    if not any(classes for _, _, classes in splits["val"]):
        raise ValueError("no validation objects. Add samples or change --seed")
    output = output.absolute()
    guard_output(source, output)
    output.mkdir(parents=True)
    for split, pairs in splits.items():
        for folder in ("images", "labels"):
            (output / folder / split).mkdir(parents=True)
        for image, label, _ in pairs:
            shutil.copyfile(image, output / "images" / split / image.name)
            shutil.copyfile(label, output / "labels" / split / label.name)
    config = {"path": str(output.resolve()), "train": "images/train",
              "val": "images/val", "names": names}
    (output / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return len(samples) - count, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="make sample data").add_argument("output", type=Path)
    commands.add_parser("check", help="validate labels and images").add_argument("source", type=Path)
    view = commands.add_parser("preview", help="export one sample with its bounding boxes")
    view.add_argument("source", type=Path)
    view.add_argument("filename", help="file name in images/")
    view.add_argument("output", type=Path)
    build = commands.add_parser("prepare", help="validate and copy into train/val folders")
    build.add_argument("source", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--val", type=float, default=0.2, help="validation fraction")
    build.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            make_demo(args.output)
            print(f"Created 12 samples in {args.output}")
        elif args.command == "preview":
            preview(args.source, args.filename, args.output)
            print(f"Saved {args.output}")
        elif args.command == "check":
            names, samples = validate(args.source)
            print(f"{len(samples)} images, {len(names)} classes")
        else:
            train, val = prepare(args.source, args.output, args.val, args.seed)
            print(f"{train} train, {val} validation. Config: {args.output / 'dataset.yaml'}")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
