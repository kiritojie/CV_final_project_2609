"""Small checks that run without downloading any CAD objects or model weights."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from model import ViewClassifier, adjacent_views, all_triples, load_head, predict_groups, spaced_views
from prepare import make_split
from render import camera, draw_triangles
from train import random_views, run_one


class ViewTests(unittest.TestCase):
    def test_camera(self):
        for a in range(0, 360, 30):
            axes = camera(a)
            np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-10)
            self.assertLess(axes[1, 2], 0)  # z 向上，图片的行号向下。

    def test_near_triangle_hides_far_triangle(self):
        points = np.array([[1., 1., 0.], [6., 1., 0.], [1., 6., 0.],
                           [1., 1., 1.], [6., 1., 5.], [1., 6., 1.]])
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        pixels = draw_triangles(points, faces, 8)
        self.assertNotEqual(pixels[2, 2], 255)
        self.assertNotEqual(pixels[2, 2], draw_triangles(points, faces[:1], 8)[2, 2])
        np.testing.assert_array_equal(pixels, draw_triangles(points, faces[::-1].copy(), 8))

    def test_split_keeps_test_and_removes_conflicts(self):
        rows = [dict(label="desk", split=split, views_sha256=h)
                for split, h in [("test", "a"), ("train", "a"), ("train", "b"), ("train", "b")]]
        make_split(rows)
        self.assertEqual([r["split"] for r in rows], ["test", "excluded", "excluded", "excluded"])

    def test_view_sets(self):
        self.assertEqual(len(set(all_triples())), 220)
        self.assertIn((0, 1, 11), adjacent_views())
        for groups in [adjacent_views(), spaced_views(3), all_triples()]:
            self.assertEqual(len(groups), len(set(groups)))
            counts = [sum(i in row for row in groups) for i in range(12)]
            self.assertEqual(len(set(counts)), 1)
        for k in [1, 2, 3, 4, 6, 12]:
            self.assertEqual(sorted(i for row in spaced_views(k) for i in row), list(range(12)))

    def test_sampling_and_pooling(self):
        x = torch.arange(12).view(1, 12, 1).repeat(10, 1, 1)
        views = random_views(x, 3, torch.Generator().manual_seed(17))
        self.assertTrue(all(len(set(row)) == 3 for row in views.squeeze(-1).tolist()))
        x = torch.randn(5, 3, 512)
        for method in ["max", "mean", "attention"]:
            model = ViewClassifier(method)
            torch.testing.assert_close(model(x), model(x[:, [1, 2, 0]]), atol=1e-6, rtol=1e-5)
            if method == "attention":
                torch.testing.assert_close(model.view_weights(x).sum(1), torch.ones(5))

    def test_saved_model_matches_validation_log(self):
        torch.manual_seed(2)
        x = torch.randn(20, 12, 512)
        y = torch.arange(20) % 10
        config = dict(epochs=2, batch_size=8, learning_rate=0.001, weight_decay=0.01)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            with (folder / "check.csv").open("w", newline="") as f:
                run_one("max3", 17, config, (x[:15], y[:15], []), (x[15:], y[15:], []),
                        folder, csv.writer(f))
            with (folder / "check.csv").open() as f:
                best = max(int(row[4]) for row in csv.reader(f))
            head = load_head(folder / "max3_s17.pt")
            pred = predict_groups(head, x[15:], all_triples())
            self.assertEqual((pred == y[15:, None]).sum().item(), best)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
