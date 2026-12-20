"""Small checks that run without downloading any CAD objects or model weights."""

import csv
import hashlib
import io
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
import torch

from balanced import camera_indices, schedule
from check_balanced import check_predictions, paired_totals
from desk_swap import camera_groups
from desk_sweep import OFFSETS, summarize as sweep_summary, totals, triple
from desk_angles import ANGLES, count_desks, save_or_check
from evaluate import paired_interval
from inspect_views import count_cases
from learn_step import first_batch
from main import angle_indices, read_input
from model import ViewClassifier, adjacent_views, all_triples, load_head, predict_groups, save_torch, spaced_views
from practice import make_layouts
from prepare import load_views, make_split, read_mesh, render_objects, rotation_key
from read_log import read_run, show_interval
from render import SIZE, camera, draw_triangles
from rotation import rotations
from sample import compare_rows, index_images, keep_sheet, load_pack, read_sheet, write_sheet
from split_groups import best_overlap, make_groups, possible_matches
from train import random_views, run_one
from turn_check import compare_turns, csv_text, group_interval, verify_starts
from tools.check_desks import paired_results
from tools.check_results import check_score
from tools.check_swap import check_pairs, compare, paired_gap, summarize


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
        rows = [dict(label="desk", split=split, group=h)
                for split, h in [("test", "a"), ("train", "a"), ("train", "b"), ("train", "b")]]
        make_split(rows)
        self.assertEqual([r["split"] for r in rows], ["test", "excluded", "excluded", "excluded"])

    def test_rotation_and_reflection(self):
        rng = np.random.default_rng(460)
        a = rng.random((12, 24, 24)) < 0.4
        b = np.roll(a, 6, axis=0)
        self.assertEqual(rotation_key(a), rotation_key(b))
        self.assertEqual(best_overlap(a, b), (1.0, 6, False))
        self.assertEqual(best_overlap(a, b[::-1, :, ::-1]), (1.0, 6, True))
        b[0, 0, 0] = ~b[0, 0, 0]
        self.assertNotEqual(rotation_key(a), rotation_key(b))
        self.assertGreater(best_overlap(a, b)[0], 0.99)

    def test_groups_join_indirect_matches(self):
        images = {}
        for key, n in enumerate([100, 99, 98, 40]):
            image = np.full((12, 10, 10), 255, dtype=np.uint8)
            image.reshape(12, -1)[:, :n] = 0
            images[key] = image
        rows = [dict(id=k, areas=np.count_nonzero(a < 255, axis=(1, 2))) for k, a in images.items()]
        pairs = make_groups(rows, images.get, 0.989)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(rows[0]["group"], rows[2]["group"])
        self.assertNotEqual(rows[0]["group"], rows[3]["group"])

    def test_area_filter_never_discards_a_match(self):
        rng = np.random.default_rng(460)
        views = rng.random((14, 12, 5, 5)) < 0.5
        areas = np.sort(views.sum(axis=(2, 3)), axis=1)
        for i in range(len(views)):
            candidates = possible_matches(areas, i, 0.35)
            for j in range(i):
                if best_overlap(views[i], views[j])[0] >= 0.35:
                    self.assertIn(j, candidates)

    def test_view_sets(self):
        self.assertEqual(len(set(all_triples())), 220)
        self.assertIn((0, 1, 11), adjacent_views())
        for groups in [adjacent_views(), spaced_views(3), all_triples()]:
            self.assertEqual(len(groups), len(set(groups)))
            counts = [sum(i in row for row in groups) for i in range(12)]
            self.assertEqual(len(set(counts)), 1)
        for k in [1, 2, 3, 4, 6, 12]:
            self.assertEqual(sorted(i for row in spaced_views(k) for i in row), list(range(12)))

    def test_fused_prediction_can_disagree_with_a_majority(self):
        # 一个物体三张都错但融合正确。另一个两票正确但融合错误。
        data = {"labels": np.array([1, 2]),
                "max1_s17": np.array([[2, 3, 3], [1, 2, 2]]),
                "max3_s17_all": np.array([[1], [3]])}
        self.assertEqual(count_cases(data, [17], [(0, 1, 2)]), (2, 1, 1, 1))

    def test_turn_wraps_to_first_view(self):
        labels = np.zeros((1, 1, 24), dtype=int)
        labels[0, 0, -1] = 1
        pred = dict(adjacent=labels, uniform=np.zeros_like(labels))
        with redirect_stdout(io.StringIO()):
            rows, gaps = compare_turns(pred, np.array([0]))
        self.assertEqual((rows[23]["start"], rows[23]["end"]), (345, 0))
        self.assertEqual(rows[23]["recovered"], 1)
        self.assertEqual(rows[22]["lost"], 1)
        self.assertAlmostEqual(gaps[0], 2 / 24)

    def test_a_label_change_can_still_be_two_errors(self):
        labels = np.ones((1, 1, 24), dtype=int)
        labels[0, 0, 1] = 2
        with redirect_stdout(io.StringIO()):
            rows, _ = compare_turns(dict(adjacent=labels, uniform=labels), np.array([0]))
        self.assertEqual(rows[0]["label_changed"], 1)
        self.assertEqual(rows[0]["both_wrong"], 1)
        self.assertEqual(rows[0]["lost"] + rows[0]["recovered"], 0)

    def test_turn_table_matches_per_object_comparison(self):
        rng = np.random.default_rng(460)
        truth = np.array([0, 1, 0, 1, 0])
        labels = {key: rng.integers(0, 2, (3, 5, 24)) for key in ["adjacent", "uniform"]}
        with redirect_stdout(io.StringIO()):
            rows, gaps = compare_turns(labels, truth)
        self.assertEqual(len(rows), 48)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(csv_text(rows))))), 48)
        right = {}
        for layout in labels:
            part = [row for row in rows if row["layout"] == layout]
            for row in part:
                self.assertEqual(row["correct"], row["both_right"] + row["lost"])
                self.assertEqual(row["total"], row["correct"] + row["both_wrong"] + row["recovered"])
            right[layout] = sum(row["both_right"] for row in part)
            self.assertEqual(sum(row["lost"] for row in part), sum(row["recovered"] for row in part))
        self.assertAlmostEqual(gaps.mean(), (right["uniform"] - right["adjacent"]) / (3 * 5 * 24))

    def test_turn_reference_rejects_missing_duplicate_or_shifted_rows(self):
        rows = [dict(layout="adjacent", start=15, total=4, correct=3)]
        ref = dict(layout="adjacent", turn="15", grid_offset="15", accuracy="0.75")
        verify_starts(rows, [ref])
        for bad in [[], [ref, ref], [dict(ref, accuracy="0.5")], [dict(ref, grid_offset="0")],
                    [ref, dict(ref, turn="45")]]:
            with self.assertRaises(ValueError):
                verify_starts(rows, bad)

    def test_turn_interval_matches_the_main_group_bootstrap(self):
        config = dict(bootstrap_seed=460, bootstrap_resamples=500)
        gaps = np.array([0.5, -0.25, 0, 0.75, -0.25])
        groups = ["a", "a", "b", "c", "d"]
        interval, _ = paired_interval(gaps, groups, config)
        np.testing.assert_allclose(group_interval(gaps, groups, config), interval)

    def test_camera_indices_and_full_rotations(self):
        self.assertEqual(angle_indices([345, 0, 30]), [23, 0, 2])
        for angles in [[0, 30], [0, 0, 30], [44, 90, 180], [0, 120, 360]]:
            with self.assertRaises(ValueError):
                angle_indices(angles)
        for layout in [[0, 1, 2], [0, 4, 8], [0, 3, 6, 9]]:
            groups = rotations(layout)
            self.assertEqual(len(groups), 12)
            for camera_id in range(12):
                self.assertEqual(sum(camera_id in g for g in groups), len(layout))

    def test_validation_exercise_uses_the_original_grid(self):
        self.assertEqual(make_layouts([0, 30, 60])[-1], [11, 0, 1])
        uniform = make_layouts([0, 120, 240])
        for group in spaced_views(3):
            self.assertEqual(sum(sorted(g) == list(group) for g in uniform), 3)
        for angles in [[0, 0, 30], [15, 135, 255]]:
            with self.assertRaises(ValueError):
                make_layouts(angles)

    def test_one_camera_changes_and_two_stay(self):
        close = make_layouts(ANGLES["adjacent"])
        opposite = make_layouts(ANGLES["opposite"])
        for start, (a, b) in enumerate(zip(close, opposite)):
            self.assertEqual(set(a) & set(b), {start, (start + 2) % 12})
            self.assertEqual(set(b) - set(a), {(start + 6) % 12})
        self.assertEqual(opposite[-1], [11, 1, 5])

    def test_retained_pair_wraps_and_keeps_its_order(self):
        self.assertEqual(camera_groups(11), {"adjacent": [11, 0, 1], "pair": [11, 1], "opposite": [11, 1, 5]})
        for start in range(12):
            groups = camera_groups(start)
            for layout in ["adjacent", "opposite"]:
                self.assertEqual(groups[layout], make_layouts(ANGLES[layout])[start])
                self.assertTrue(set(groups["pair"]) < set(groups[layout]))

    def test_swap_keeps_all_eight_possible_outcomes(self):
        rows = []
        for near in ["sofa", "desk"]:
            for pair in ["table", "desk"]:
                for far in ["table", "desk"]:
                    rows.append(dict(id="d", adjacent=near, pair=pair, opposite=far))
        patterns, desks = summarize(rows)
        self.assertEqual(len(patterns), 8)
        self.assertEqual(set(patterns.values()), {1})
        self.assertEqual(desks["d"], dict(trials=8, adjacent=4, pair=4, opposite=4))

    def test_swap_requires_both_original_triples_and_every_pair(self):
        reference, rows = [], []
        for start in range(0, 360, 30):
            for layout, angles in ANGLES.items():
                a, b, c = [(start + offset) % 360 for offset in angles]
                reference.append(dict(id="d", seed=17, start=start, truth="desk", prediction="desk",
                                      layout=layout, a=a, b=b, c=c))
            rows.append(dict(id="d", seed=17, start=start, truth="desk", adjacent="desk", pair="table",
                             opposite="desk", p_desk_adjacent=.95, p_desk_pair=.23, p_desk_opposite=.8))
        check_pairs(rows, reference, ["d"], [17])
        for bad in [rows[:-1], rows + [rows[0]]]:
            with self.assertRaises(ValueError):
                check_pairs(bad, reference, ["d"], [17])
        for change in [dict(pair="unknown"), dict(p_desk_pair=float("nan")), dict(p_desk_pair=.9),
                       dict(opposite="table", p_desk_opposite=.3), dict(p_desk_adjacent=.01)]:
            with self.assertRaises(ValueError):
                check_pairs([dict(rows[0], **change)] + rows[1:], reference, ["d"], [17])

    def test_swap_replay_checks_scores_and_labels(self):
        row = dict(id="d", start=30, pair="desk", p_desk_pair="0.701")
        compare([row], [dict(row, p_desk_pair="0.70101")])
        for change in [dict(pair="chair"), dict(p_desk_pair="0.702"), dict(p_desk_pair="nan")]:
            with self.assertRaises(ValueError):
                compare([row], [dict(row, **change)])

    def test_desk_bootstrap_resamples_objects(self):
        # One desk supplies many more rows but each desk has the same weight.
        desks = {"a": dict(adjacent=0, opposite=1, trials=1),
                 "b": dict(adjacent=100, opposite=0, trials=100),
                 "c": dict(adjacent=2, opposite=2, trials=3)}
        result = paired_gap(desks)
        self.assertEqual(result[0], 0)
        self.assertEqual(result[-2:], (-50, 50))
        self.assertEqual(result, paired_gap(dict(reversed(desks.items()))))

    def test_sweep_uses_every_unused_position_once(self):
        for start in range(0, 360, 30):
            positions = [triple(start, d) for d in OFFSETS]
            self.assertEqual(len(positions), 10)
            self.assertEqual({tuple(group[:2]) for group in positions}, {(start, (start + 60) % 360)})
            missing = set(range(0, 360, 30)) - {start, (start + 60) % 360}
            self.assertEqual({group[2] for group in positions}, missing)
        for a, d in [(0, 0), (0, 60), (0, 45), (15, 180), (-30, 150)]:
            with self.assertRaises(ValueError):
                triple(a, d)

    def test_sweep_reuses_the_same_triples_after_rotation(self):
        # +120 and +300 trace out the same sets of three views at different starts.
        a = [sorted(triple(x, 120)) for x in range(0, 360, 30)]
        b = [sorted(triple(x, 300)) for x in range(0, 360, 30)]
        self.assertEqual(sorted(a), sorted(b))
        self.assertEqual(triple(330, 210), [330, 30, 180])

    def test_sweep_rejects_incomplete_or_changed_results(self):
        row = dict(id="sample", seed=17, start=330, truth="desk")
        pair = dict(row, adjacent="desk", opposite="desk", p_desk_adjacent=".5", p_desk_opposite=".5")
        for d in OFFSETS:
            row[f"view_{d}"] = "desk"
            row[f"p_{d}"] = ".5"
        self.assertEqual(totals([row], [pair])["sample"][180], 1)
        for bad in [[], [row, row], [dict(row, view_180="table")],
                    [dict(row, p_150="nan")], [dict(row, view_210="invalid")]]:
            with self.assertRaises(ValueError):
                totals(bad, [pair])

    def test_sweep_on_validation_only_does_not_require_test_evaluation(self):
        desk = {angle: 1 for angle in OFFSETS}
        desk["n"] = 3
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            rows = sweep_summary(folder, {"a": desk, "b": desk})
            self.assertEqual(rows, [[angle, 2, 6, None] for angle in OFFSETS])
            (folder / "angles.csv").write_text("a,b,c,validation\n0,30,60,0.9\n")
            with self.assertRaises(ValueError):
                sweep_summary(folder, {"a": desk, "b": desk})

    def test_training_exposes_every_camera_nine_times(self):
        n = 13
        starts, orders = schedule(n, 17)
        repeat, same_order = schedule(n, 17)
        self.assertTrue(torch.equal(starts, repeat) and torch.equal(orders, same_order))
        self.assertFalse(torch.equal(starts, schedule(n, 42)[0]))
        for order in orders:
            self.assertEqual(sorted(order.tolist()), list(range(n)))
        for angles in ANGLES.values():
            use = camera_indices(starts, angles)
            self.assertEqual(use.shape, (36, n, 3))
            expected = (starts[:, :, None] + torch.tensor(angles) // 30) % 12
            self.assertTrue(torch.equal(use, expected))
            for i in range(n):
                self.assertEqual(torch.bincount(use[:, i].flatten()).tolist(), [9] * 12)
                for block in use.split(12):
                    self.assertEqual(torch.bincount(block[:, i].flatten()).tolist(), [3] * 12)

    def test_balanced_pairs_keep_each_object_together(self):
        # 三张书桌的变化为 +1、0、-1。复制起点不能让区间变窄。
        hit = np.zeros((3, 3, 3, 3, 1), dtype=bool)
        hit[:, :, 2, 0] = True
        hit[:, :, 0, 2] = True
        desk = np.ones(3, dtype=bool)
        once = paired_totals(hit, desk)
        repeated = paired_totals(np.repeat(hit, 12, axis=-1), desk)
        self.assertEqual(once, repeated)
        self.assertEqual([once[0][k] for k in ["higher", "equal", "lower"]], [1, 1, 1])
        self.assertEqual(float(once[3]["mean_pp"]), 0)

    def test_uniform_score_and_f1_have_separate_checks(self):
        truth = np.arange(10)
        pred = truth.reshape(-1, 1)
        score = dict(run="toy", groups=1, accuracy=1.0, macro_f1=1.0)
        np.testing.assert_array_equal(check_score(pred, truth, score), np.eye(10))
        for key in ["accuracy", "macro_f1"]:
            with self.assertRaises(AssertionError):
                check_score(pred, truth, dict(score, **{key: 0.99}))

    def test_score_for_a_subset_without_all_ten_classes(self):
        # 类别 0 和 1 的 F1 均为 0.5，剩余类别既没出现也没被预测。
        score = dict(run="toy", groups=2, accuracy=0.5, macro_f1=0.5)
        check_score(np.array([[0, 1], [1, 0]]), np.array([0, 1]), score)

    def test_balanced_predictions_match_labels_and_rotations(self):
        ids = ["desk_0001", "night_stand_0002"]
        labels = np.array([3, 6])
        pred = np.zeros((3, 3, 3, 2, 12), dtype=int)
        check_predictions(ids, labels, pred)
        with self.assertRaises(ValueError):
            check_predictions(ids, labels[::-1], pred)
        pred[0, 0, 2, 0, 4] = 1
        with self.assertRaises(AssertionError):
            check_predictions(ids, labels, pred)
        pred[0, 0, 2, 0, 4] = -1
        with self.assertRaises(ValueError):
            check_predictions(ids, labels, pred)

    def test_desk_pairing_keeps_repeated_views_together(self):
        rows = []
        for layout, angles in ANGLES.items():
            for group in make_layouts(angles):
                a, b, c = [i * 30 for i in group]
                label = "table" if layout == "opposite" and a == 0 else "desk"
                rows.append(dict(id="desk_x", seed=7, start=a, layout=layout, a=a, b=b, c=c,
                                 truth="desk", prediction=label))
        totals, swaps = paired_results(rows, [7], ["desk_x"])
        self.assertEqual(totals["fixed", "desk_x"]["opposite"], 0)
        self.assertEqual(totals["rotated", "desk_x"]["opposite"], 11)
        self.assertEqual(swaps[True, False], 1)
        self.assertEqual(count_desks(rows), [dict(id="desk_x", trials=12,
                                                  adjacent=12, opposite=11, uniform=12)])
        for bad in [rows[:-1], rows + [rows[0]], [dict(rows[0], c=90)] + rows[1:],
                    rows[:-1] + [dict(rows[-1], prediction="chair")]]:
            with self.assertRaises(ValueError):
                paired_results(bad, [7], ["desk_x"])

    def test_desk_results_cannot_overwrite_the_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "scores.csv"
            save_or_check(csv_path, [dict(score=3)], True)
            before = csv_path.read_bytes()
            with self.assertRaises(ValueError):
                save_or_check(csv_path, [dict(score=2)], True)
            self.assertEqual(csv_path.read_bytes(), before)

    def test_offline_batch_reuses_the_actual_training_draw(self):
        names = [f"desk_{i}" for i in range(7)]
        rows = [dict(id=name, label="desk", split="train") for name in names]
        rows.append(dict(id="desk_test", label="desk", split="test"))
        x = torch.arange(7 * 12 * 512).reshape(7, 12, 512).float()
        y = torch.full((7,), 3)
        rng = torch.Generator().manual_seed(17)
        batch = torch.randperm(len(x), generator=rng)[:4]
        expected = random_views(x, 3, rng)[batch]
        with (
            tempfile.TemporaryDirectory() as directory,
            redirect_stdout(io.StringIO()),
            patch("learn_step.read_split", return_value=rows),
            patch("learn_step.split_digest", return_value="test"),
            patch("learn_step.PACK", Path(directory) / "batch.pt"),
        ):
            with patch("learn_step.load_features"), patch("learn_step.get_split", return_value=(x, y, names)):
                first_batch(4, "make")
            views, labels = first_batch(4, "pack")
            self.assertTrue(torch.equal(expected, views))
            self.assertTrue(torch.equal(y[batch], labels))
            rows.reverse()
            with self.assertRaises(ValueError):
                first_batch(4, "pack")

    def test_pack_preserves_pixels_and_order(self):
        rng = np.random.default_rng(460)
        views = rng.integers(0, 256, (24, SIZE, SIZE), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "views.png"
            write_sheet(file, views)
            np.testing.assert_array_equal(read_sheet(file), views)

    def test_cached_features_cannot_hide_a_changed_picture(self):
        rows = [dict(id="desk_x", label="desk")]
        with tempfile.TemporaryDirectory() as d:
            files = Path(d)
            (files / "images").mkdir()
            image = files / "images/desk_x.png"
            data = files / "features.pt"
            save_torch(dict(ids=["desk_x"], features=torch.zeros(1, 24, 512)), data)
            pictures = np.zeros((24, SIZE, SIZE), dtype=np.uint8)
            write_sheet(image, pictures)
            with (
                patch("sample.sample_rows", return_value=rows),
                patch("sample.SAMPLES", files),
                patch("sample.PACK", data),
                patch("sample.IMAGE_INDEX", files / "image_hashes.csv"),
            ):
                index_images(rows, [pictures])
                self.assertEqual(load_pack().shape, (1, 24, 512))
                pictures[23, 0, 0] = 1
                write_sheet(image, pictures)
                with self.assertRaisesRegex(ValueError, "desk_x"):
                    load_pack()

    def test_empty_png_stops_before_loading_encoder(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "empty.png"
            file.touch()
            with self.assertRaisesRegex(ValueError, "Empty image"):
                read_input(file, [0, 120, 240])
            with self.assertRaisesRegex(ValueError, "Empty image"):
                read_sheet(file)

    def test_rerender_keeps_a_changed_sheet(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "desk_x.png"
            images = np.zeros((24, SIZE, SIZE), dtype=np.uint8)
            keep_sheet(path, images)
            saved = path.read_bytes()
            images[0, 0, 0] = 255
            with self.assertRaisesRegex(ValueError, "Original file kept"):
                keep_sheet(path, images)
            self.assertEqual(path.read_bytes(), saved)

    def test_training_views_in_chinese_folder(self):
        # 训练缓存是纵向排列的 12 张图，与 24 张图的样例拼图不同。
        views = np.arange(12, dtype=np.uint8)[:, None, None] * np.ones((12, SIZE, SIZE), np.uint8)
        with tempfile.TemporaryDirectory(prefix="视角 缓存 ") as directory:
            folder = Path(directory)
            path = folder / "desk_0205.png"
            ok, data = cv2.imencode(".png", views.reshape(12 * SIZE, SIZE))
            self.assertTrue(ok)
            path.write_bytes(data.tobytes())
            with patch("prepare.VIEWS", folder):
                np.testing.assert_array_equal(load_views("desk_0205"), views)
                path.write_bytes(b"")
                with self.assertRaises(ValueError):
                    load_views("desk_0205")

    def test_zip_reads_are_serial_and_output_order_is_stable(self):
        reader = threading.get_ident()
        names = [f"item_{i}.off" for i in range(40)]

        def read(name):
            self.assertEqual(threading.get_ident(), reader)
            return name.encode()

        archive = Mock()
        archive.read.side_effect = read
        with patch("prepare.save_object", side_effect=lambda name, raw: (name, raw)):
            results = list(render_objects(archive, names, 3, False))
        self.assertEqual(results, [(name, name.encode()) for name in names])

    def test_retry_checks_the_archive_before_reading_again(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.zip"
            with ZipFile(path, "w") as output:
                output.writestr("test.off", b"ok")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            broken = Mock()
            broken.read.side_effect = BadZipFile("Read failed")
            with patch("prepare.ARCHIVE", path), redirect_stdout(io.StringIO()):
                with patch("prepare.SHA256", digest):
                    self.assertEqual(read_mesh(broken, "test.off"), b"ok")
                with patch("prepare.SHA256", "wrong"), self.assertRaises(ValueError):
                    read_mesh(broken, "test.off")

    def test_changed_replay_values_are_detected(self):
        row = dict(id="desk_0205", truth="desk", run="max3_s17", degrees="0 120 240",
                   prediction="desk", probability="0.750000")
        compare_rows([row], [dict(row, probability="0.750005")])
        for field, value in [("probability", "0.76"), ("probability", "nan"),
                             ("prediction", "table"), ("degrees", "0 30 60")]:
            with self.assertRaises(ValueError):
                compare_rows([row], [dict(row, **{field: value})])

    def test_checkpoint_bytes_do_not_depend_on_path(self):
        values = {"features": torch.arange(10)}
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "sample.pt"
            second = Path(directory) / "测试 文件.pt"
            save_torch(values, first)
            save_torch(values, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            saved = torch.load(second, weights_only=True)
            self.assertTrue(torch.equal(values["features"], saved["features"]))

    def test_bootstrap_keeps_related_objects_together(self):
        config = dict(bootstrap_seed=460, bootstrap_resamples=500)
        # 两个同组物体一正一负。每次抽样都必须相互抵消。
        interval, grouped = paired_interval([1, -1, 0], ["a", "a", "b"], config)
        self.assertEqual(interval, [0, 0])
        self.assertEqual(grouped["n"], 2)
        _, grouped = paired_interval([1, 1, 0], ["a", "a", "b"], config)
        self.assertEqual(grouped["effect"], 0.5)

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
            with (folder / "check.csv").open("w", newline="") as f, redirect_stdout(io.StringIO()):
                run_one("max3", 17, config, (x[:15], y[:15], []), (x[15:], y[15:], []),
                        folder, csv.writer(f))
            with (folder / "check.csv").open() as f:
                best = max(int(row[4]) for row in csv.reader(f))
            head = load_head(folder / "max3_s17.pt")
            pred = predict_groups(head, x[15:], all_triples())
            self.assertEqual((pred == y[15:, None]).sum().item(), best)

    def test_curve_interval_keeps_the_first_best_epoch(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "history.csv"
            file.write_text("run,epoch,train_loss,val_accuracy\n"
                            "one,1,1.2,0.9\none,2,0.7,0.9\ntwo,1,0.5,0.8\n", encoding="utf-8")
            rows = read_run(file, "one")
            self.assertEqual(len(rows), 2)
            with redirect_stdout(io.StringIO()) as output:
                show_interval(rows, 2, 2)
            self.assertIn("0.7000", output.getvalue())
            self.assertNotIn("1.2000", output.getvalue())
            self.assertTrue(output.getvalue().strip().endswith("1"))
            with self.assertRaises(ValueError):
                show_interval(rows, 0, 2)
            with self.assertRaises(ValueError):
                read_run(file, "absent")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
