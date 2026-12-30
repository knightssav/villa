"""Exercise point imports through the existing label image converter."""

from __future__ import annotations

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from vc_reader.reader import open_group

from vesuvius.ink_detection.preprocessing import create_label_zarrs, points_to_labels


class TestPointLabels(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.csv = Path(root.name) / "points.csv"
        self.output = Path(root.name) / "w060"
        self.args = [str(self.csv), str(self.output), "--width", "37", "--height", "23"]

    def test_pair_round_trip_and_downsampling(self):
        self.csv.write_text("x,y,ink\n35,21,1\n0,2,0\n36,22,\n", encoding="utf-8")
        self.assertEqual(points_to_labels.main(self.args + ["--version", "2"]), 0)
        ink = np.zeros((23, 37), dtype=np.uint8)
        ink[21, 35] = 255
        observed = ink.copy()
        observed[2, 0] = 255
        paths = {
            self.output / "w060_inklabels_v2.tif": ink,
            self.output / "w060_supervision_mask_v2.tif": observed,
        }
        self.assertCountEqual(create_label_zarrs.find_target_images(self.output), paths)
        for path, expected in paths.items():
            with Image.open(path) as image:
                self.assertEqual((image.n_frames, image.mode), (1, "L"))
                np.testing.assert_array_equal(np.asarray(image), expected)
            create_label_zarrs.convert_image(path, levels=2)
            group = open_group(path.with_suffix(".zarr"))
            z = create_label_zarrs.DEFAULT_LABEL_SLICE
            np.testing.assert_array_equal(group["0"][z], expected)
            np.testing.assert_array_equal(group["1"][z], expected[::2, ::2])

    def test_negative_only_and_no_replacement(self):
        self.csv.write_text("x,y,ink\n36,22,0\n", encoding="utf-8")
        points_to_labels.main(self.args)
        self.csv.write_text("x,y,ink\n36,22,1\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            points_to_labels.main(self.args)
        with Image.open(self.output / "w060_inklabels.tif") as image:
            self.assertFalse(np.asarray(image).any())
        with Image.open(self.output / "w060_supervision_mask.tif") as image:
            self.assertEqual(image.getpixel((36, 22)), 255)

    def test_bad_csv_leaves_no_segment(self):
        for data in (
            "y,x,ink\n1,2,1", "x,y,ink\n1,2,", "x,y,ink\n1,2,0\n1,2,",
            "x,y,ink\n37,2,0", "x,y,ink\n0,23,1", "x,y,ink\n-1,2,1",
            "x,y,ink\n1.5,2,1", "x,y,ink\n1,2,2", "x,y,ink\n0,1,1,0",
        ):
            with self.subTest(data=data), redirect_stderr(StringIO()):
                self.csv.write_text(data, encoding="utf-8")
                with self.assertRaises(SystemExit):
                    points_to_labels.main(self.args)
                self.assertFalse(self.output.exists())

    def test_second_write_failure_removes_partial_pair(self):
        self.csv.write_text("x,y,ink\n1,2,1\n", encoding="utf-8")
        def write(path, *args, **kwargs):
            if "supervision" in path.name:
                raise OSError("Failed to write supervision mask")
            path.touch()

        with patch.object(points_to_labels.images, "write_tiff", side_effect=write):
            with self.assertRaises(OSError):
                points_to_labels.main(self.args)
        self.assertFalse(self.output.exists())
