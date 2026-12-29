"""Tests with made-up scores and blank pictures: no download or face photos."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import measure_accuracy

SCORES = np.array([0.1, 0.2, 0.5, 0.4, 0.8, 0.9])
SAME = np.array([False, False, False, True, True, True])


def found_face(x, y, width, height):
    return (x, y, width, height, 0.9, (0.0,) * 10)


MIDDLE = found_face(80, 70, 90, 110)
BYSTANDER = found_face(150, 60, 100, 140)  # larger, but at the side


class RateTests(unittest.TestCase):
    def test_error_rates(self):
        for cutoff, expected in ((0.3, (1 / 3, 0)), (0.6, (0, 1 / 3)), (0, (1, 0))):
            rates = measure_accuracy.error_rates(SCORES, SAME, cutoff)
            np.testing.assert_allclose(rates, expected)

    def test_a_score_on_the_cutoff_is_accepted_like_in_the_app(self):
        rates = measure_accuracy.error_rates(SCORES, SAME, 0.5)
        np.testing.assert_allclose(rates, (1 / 3, 1 / 3))

    def test_best_cutoff_separates_the_groups(self):
        scores = np.array([0.1, 0.2, 0.6, 0.7])
        same = np.array([False, False, True, True])
        self.assertAlmostEqual(measure_accuracy.best_cutoff(scores, same), 0.4)

    def test_best_cutoff_treats_both_rates_equally(self):
        # Nine same pairs and one different pair: accepting all is not best.
        scores = np.array([0.5, 0.4, *np.linspace(0.6, 0.9, 8)])
        same = np.array([False] + [True] * 9)
        self.assertAlmostEqual(measure_accuracy.best_cutoff(scores, same), 0.55)


class TenFoldTests(unittest.TestCase):
    def test_each_fold_is_tested_with_a_cutoff_from_the_others(self):
        # Two folds. Each one's best cut-off is wrong for half of the other.
        scores = np.array([0.1, 0.3, 0.5, 0.7])
        same = np.array([False, True, False, True])
        with patch("measure_accuracy.FOLD_SIZE", 2):
            result = measure_accuracy.ten_fold_accuracy(scores, same)
        np.testing.assert_allclose(result, (0.5, 0.2, 0.6))

    def test_report_counts_missing_faces(self):
        scores, same = np.append(SCORES, np.nan), np.append(SAME, True)
        with patch("measure_accuracy.ten_fold_accuracy", return_value=(0.9, 0.3, 0.4)):
            text = measure_accuracy.ten_fold_report(
                scores, same, {"a": True, "b": False}
            )
        self.assertIn("each fold: 90.00% (cut-offs from 0.300 to 0.400)", text)
        self.assertIn("our 0.363: 83.33%", text)
        self.assertIn("False accepts with our cut-off: 1 of 3", text)
        self.assertIn("No face found: 1 of 2", text)
        self.assertIn("Pairs left out because of that: 1.", text)


class PhotoTests(unittest.TestCase):
    def read_blank(self, faces):
        """Run read_face() on a blank photo with pretend models."""
        photo = np.zeros((250, 250, 3), dtype=np.uint8)
        self.detector, self.comparer = MagicMock(), MagicMock()
        self.detector.detect.return_value = faces
        with (
            patch("measure_accuracy.cv2.imread", return_value=photo) as self.imread,
            patch("measure_accuracy.detector", self.detector, create=True),
            patch("measure_accuracy.comparer", self.comparer, create=True),
        ):
            return measure_accuracy.read_face("a.jpg")

    def test_pair_list_is_read(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "pairs.txt").write_text(
                "10\t300\nA_B\t1\t12\nA_B\t2\tC_D\t3\n", "utf-8"
            )
            pairs, same = measure_accuracy.read_pairs(folder, "10-fold")
        a, c = folder / "lfw" / "A_B", folder / "lfw" / "C_D"
        self.assertEqual(
            pairs,
            [
                (str(a / "A_B_0001.jpg"), str(a / "A_B_0012.jpg")),
                (str(a / "A_B_0002.jpg"), str(c / "C_D_0003.jpg")),
            ],
        )
        self.assertEqual(same.tolist(), [True, False])

    def test_photo_is_full_size_and_the_middle_face_is_used(self):
        for faces in ([MIDDLE, BYSTANDER], [BYSTANDER, MIDDLE]):
            self.read_blank(faces)
            self.imread.assert_called_once_with("a.jpg")  # colour is the default
            self.assertEqual(self.detector.detect.call_args[0][0].shape, (250, 250, 3))
            self.assertEqual(self.comparer.face_numbers.call_args[0][1], MIDDLE)

    def test_photo_without_a_face(self):
        self.assertEqual(self.read_blank([]), ("a.jpg", None))

    def test_missing_photo_is_an_error(self):
        with patch("measure_accuracy.cv2.imread", return_value=None):
            with self.assertRaises(OSError):
                measure_accuracy.read_face("missing.jpg")

    def test_pairs_with_a_missing_face_get_no_score(self):
        comparer = MagicMock()
        comparer.sface.match.return_value = 0.7
        scores = measure_accuracy.score_pairs(
            [("a", "b"), ("a", "c")], {"a": 1, "b": 2, "c": None}, comparer
        )
        np.testing.assert_array_equal(scores, [0.7, np.nan])


class ResultTests(unittest.TestCase):
    def test_report_leaves_out_and_counts_pairs_without_faces(self):
        scores = np.append(SCORES, [np.nan, np.nan])
        same = np.append(SAME, [True, False])
        text = measure_accuracy.report(
            scores, same, {"Ours": 0.3}, {"a": True, "b": False}, 99
        )
        self.assertIn("| Ours: 0.300 | 33.33% (1 of 3) | 0.00% (0 of 3) |", text)
        self.assertIn("No face found: 1 of 2 different test photos", text)
        self.assertIn("2 of 8 (1 same person, 1 different people)", text)

    def run_main(self, train_photo, test_photo):
        """Run main() on made-up scores and return its code and saved files."""
        train_same = np.array([False, False, True, True])
        parts = {
            "train": ([(train_photo, "t")], train_same),
            "test": ([(test_photo, "u")], SAME),
            "10-fold": ([("fold", "f")], SAME),
        }
        scores = {"t": np.array([0.1, 0.2, 0.6, 0.7]), "u": SCORES, "f": SCORES}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("measure_accuracy.RESULTS_FOLDER", Path(folder) / "results"),
            patch("measure_accuracy.FaceDetector"),
            patch("measure_accuracy.FaceComparer"),
            patch("measure_accuracy.download_lfw"),
            patch("measure_accuracy.read_pairs", side_effect=lambda _, p: parts[p]),
            patch("measure_accuracy.read_faces", side_effect=lambda p: {x: 1 for x in p}),
            patch(
                "measure_accuracy.score_pairs",
                side_effect=lambda pairs, *_: scores[pairs[0][1]],
            ),
            patch("measure_accuracy.ten_fold_accuracy", return_value=(0.9, 0.3, 0.4)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = measure_accuracy.main()
            files = {p.name: p.read_text() for p in Path(folder).glob("results/*")}
        return code, files

    def test_cutoff_comes_from_train_and_only_two_files_are_saved(self):
        code, files = self.run_main("a", "b")
        self.assertEqual(code, 0)
        self.assertEqual(sorted(files), ["accuracy.md", "accuracy.svg"])
        self.assertIn("Best on train: 0.400", files["accuracy.md"])
        self.assertIn("Standard 10-fold test", files["accuracy.md"])
        self.assertIn("<svg", files["accuracy.svg"])

    def test_a_photo_in_both_parts_stops_the_run(self):
        self.assertEqual(self.run_main("a", "a"), (1, {}))


if __name__ == "__main__":
    unittest.main()
