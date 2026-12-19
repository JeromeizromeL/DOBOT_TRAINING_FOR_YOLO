import shutil
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image, UnidentifiedImageError

import dataset


class DatasetTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "source"
        self.output = Path(temp.name) / "split"
        dataset.make_demo(self.source)
        self.label = self.source / "labels/bench_00.txt"
        self.image = self.source / "images/bench_00.png"

    def test_demo_split_and_reproducibility(self):
        self.assertEqual(dataset.prepare(self.source, self.output, 0.25), (9, 3))
        config = yaml.safe_load((self.output / "dataset.yaml").read_text())
        self.assertEqual(config["names"], ["red_block", "blue_block"])
        self.assertEqual(Path(config["path"]), self.output.resolve())
        second = self.output.with_name("second")
        dataset.prepare(self.source, second, 0.25)
        seen = set()
        for split in ("train", "val"):
            for image in (self.output / config[split]).iterdir():
                self.assertNotIn(image.name, seen)
                seen.add(image.name)
                self.assertTrue((second / config[split] / image.name).is_file())
                label = image.stem + ".txt"
                self.assertEqual(
                    (self.output / "labels" / split / label).read_bytes(),
                    (self.source / "labels" / label).read_bytes(),
                )
        self.assertEqual(len(seen), 12)

    def test_explicit_background_and_missing_label(self):
        self.label.write_text("")
        dataset.validate(self.source)
        self.label.unlink()
        with self.assertRaisesRegex(ValueError, "missing label"):
            dataset.prepare(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_bad_rows_have_line_numbers(self):
        for row in ("1 0 1", "2 .5 .5 .1 .1", "1 nan .5 .1 .1", "0 .05 .5 .2 .3",
                    "0 .2 .4 .3 0", "0 .5 .5 .4 .4\n0 .5 .5 .4 .4"):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, r"bench_00.txt:\d:"):
                self.label.write_text(row)
                dataset.validate(self.source)

    def test_orphan_label(self):
        self.label.with_name("extra.txt").write_text("")
        with self.assertRaisesRegex(ValueError, "unmatched"):
            dataset.validate(self.source)

    def test_image_integrity_and_leakage(self):
        shutil.copyfile(self.image, self.image.with_name("other.png"))
        with self.assertRaisesRegex(ValueError, "same pixels"):
            dataset.validate(self.source)
        self.image.write_bytes(b"invalid image")
        with self.assertRaises(UnidentifiedImageError):
            dataset.validate(self.source)

    def test_no_overwrite(self):
        self.output.mkdir()
        marker = self.output / "dataset.yaml"
        marker.write_text("keep this")
        with self.assertRaises(FileExistsError):
            dataset.prepare(self.source, self.output)
        self.assertEqual(marker.read_text(), "keep this")
        with self.assertRaises(FileExistsError):
            dataset.make_demo(self.source)
        with self.assertRaisesRegex(ValueError, "modify the source"):
            dataset.prepare(self.source, self.image.parent / "nested")

    def test_empty_training_class(self):
        (self.source / "classes.txt").write_text("red\nblue\ngreen\n")
        with self.assertRaisesRegex(ValueError, "green"):
            dataset.prepare(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_preview_centers_and_source_preservation(self):
        target = self.output / "report.png"
        path = self.source / "images/bench_02.png"
        original = path.read_bytes()
        dataset.preview(self.source, path.name, target)
        with Image.open(target) as report:
            self.assertEqual(report.format, "PNG")
            self.assertEqual(report.size, (1280, 728))
            # A white crosshair is drawn over each labeled object's center.
            for x, y in ((74, 118), (234, 191)):
                point = (round(40 + 2.4 * x), round(124 + 2.4 * y))
                self.assertEqual(report.getpixel(point), (255, 255, 255))
        self.assertEqual(original, path.read_bytes())
        with self.assertRaises(FileExistsError):
            dataset.preview(self.source, path.name, target)

    def test_preview_rejects_missing_or_unsafe_paths(self):
        target = self.output / "report.png"
        with self.assertRaisesRegex(ValueError, "no such sample"):
            dataset.preview(self.source, "missing.jpg", target)
        with self.assertRaisesRegex(ValueError, "modify the source"):
            dataset.preview(self.source, self.image.name, self.image.parent / "output.png")
        with self.assertRaisesRegex(ValueError, "png"):
            dataset.preview(self.source, self.image.name, self.output / "report.jpg")
        self.assertFalse(self.output.exists())

    def test_invalid_fraction(self):
        for value in (0, 1, -1, float("nan")):
            with self.assertRaises(ValueError):
                dataset.prepare(self.source, self.output, value)
