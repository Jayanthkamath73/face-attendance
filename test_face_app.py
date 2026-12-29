"""Tests that need no camera, no internet and no face photos."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import download_model
import face_comparer
import face_detector
import main


def picture(width=1280, height=720, brightness=100):
    return np.full((height, width, 3), brightness, dtype=np.uint8)


def yunet_face(x, y, width, height, score):
    """One YuNet row: box, 10 landmark numbers, then the score."""
    return [x, y, width, height] + [0] * 10 + [score]


def found_face(x=200, y=100, width=160, height=180, score=0.93):
    """One face as FaceDetector returns it."""
    return (x, y, width, height, score, (0.0,) * 10)


class DetectorTests(unittest.TestCase):
    def make_detector(self, faces):
        with tempfile.NamedTemporaryFile(suffix=".onnx") as model:
            with patch("face_detector.cv2.FaceDetectorYN.create") as create:
                detector = face_detector.FaceDetector(model.name)
        self.create = create
        rows = None if faces is None else np.array(faces, dtype=np.float32)
        detector.yunet.detect.return_value = (1, rows)
        return detector

    def test_boxes_are_scaled_back_to_a_wide_frame(self):
        detector = self.make_detector([yunet_face(100, 50, 80, 90, 0.93)])
        [face] = detector.detect(picture(1280, 720))
        self.assertEqual(face[:4], (200, 100, 160, 180))
        self.assertAlmostEqual(face[4], 0.93, places=5)
        detector.yunet.setInputSize.assert_called_with((640, 360))
        self.assertEqual(detector.yunet.detect.call_args[0][0].shape, (360, 640, 3))

    def test_boxes_stay_the_same_on_a_640_wide_frame(self):
        detector = self.make_detector([yunet_face(100, 50, 80, 90, 0.93)])
        [face] = detector.detect(picture(640, 480))
        self.assertEqual(face[:4], (100, 50, 80, 90))
        detector.yunet.setInputSize.assert_called_with((640, 480))

    def test_landmarks_are_scaled_like_the_box(self):
        row = [100, 50, 80, 90, *range(1, 11), 0.93]
        # 1280 x 721 shrinks to 640 x 360, so x and y scale differently.
        [face] = self.make_detector([row]).detect(picture(1280, 721))
        for index, value in enumerate(face[5]):
            scale = 2 if index % 2 == 0 else 721 / 360
            self.assertAlmostEqual(value, (index + 1) * scale, places=4)
        self.assertEqual(len(face[5]), 10)

    def test_no_faces_gives_an_empty_list(self):
        self.assertEqual(self.make_detector(None).detect(picture()), [])

    def test_min_score_is_given_to_yunet(self):
        with patch("face_detector.MIN_SCORE", 0.55):
            self.make_detector(None)
        self.assertEqual(self.create.call_args[0][3], 0.55)


class DrawingTests(unittest.TestCase):
    def test_no_faces_leaves_the_picture_alone(self):
        frame = picture()
        face_detector.draw_faces(frame, [])
        self.assertTrue((frame == picture()).all())

    def test_one_and_several_faces_are_drawn_with_scores(self):
        one = [found_face(score=0.934)]
        several = one + [found_face(600, 300, 100, 120, 0.81)]
        for faces, labels in ((one, ["0.93"]), (several, ["0.93", "0.81"])):
            with self.subTest(count=len(faces)):
                frame = picture()
                with patch(
                    "face_detector.cv2.putText", wraps=face_detector.cv2.putText
                ) as put_text:
                    face_detector.draw_faces(frame, faces)
                self.assertEqual([c[0][1] for c in put_text.call_args_list], labels)
                for x, y, width, height, _, _ in faces:
                    self.assertEqual(tuple(frame[y, x]), face_detector.GREEN)
                    self.assertEqual(
                        tuple(frame[y + height, x + width]), face_detector.GREEN
                    )


    def test_text_stays_inside_the_picture(self):
        text = "Different person 0.123"
        (text_width, _), _ = face_detector.cv2.getTextSize(
            text, face_detector.FONT, face_detector.TEXT_SIZE, 2
        )
        for x, y, place in (
            (-50, -50, (0, 25)),
            (5000, 5000, (1280 - text_width, 710)),
        ):
            with patch("face_detector.cv2.putText") as put_text:
                face_detector.draw_text(picture(), text, x, y)
            self.assertEqual(put_text.call_args[0][2], place)


class ComparerTests(unittest.TestCase):
    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix=".onnx") as model:
            with patch("face_comparer.cv2.FaceRecognizerSF.create"):
                self.comparer = face_comparer.FaceComparer(model.name)
        self.sface = self.comparer.sface
        self.sface.feature.return_value = np.ones((1, 128), dtype=np.float32)
        self.sface.match.return_value = 0.5

    def test_the_largest_face_is_remembered(self):
        faces = [found_face(width=50), found_face(x=700, width=300), found_face()]
        self.assertTrue(self.comparer.remember(picture(), faces))
        row = self.sface.alignCrop.call_args[0][1]
        self.assertEqual(row.shape, (1, 15))
        self.assertEqual(row[0, :4].tolist(), [700, 100, 300, 180])

    def test_landmarks_and_score_are_in_yunet_order(self):
        face = (1, 2, 3, 4, 0.5, tuple(range(10, 20)))
        self.comparer.remember(picture(), [face])
        row = self.sface.alignCrop.call_args[0][1]
        self.assertEqual(row[0].tolist(), [1, 2, 3, 4, *range(10, 20), 0.5])

    def test_no_face_keeps_the_old_one(self):
        self.comparer.remember(picture(), [found_face()])
        old = self.comparer.remembered
        self.assertFalse(self.comparer.remember(picture(), []))
        self.assertIs(self.comparer.remembered, old)

    def test_forget_stops_comparing(self):
        self.comparer.remember(picture(), [found_face()])
        self.assertEqual(self.comparer.compare(picture(), found_face()), 0.5)
        self.comparer.forget()
        self.assertIsNone(self.comparer.remembered)
        self.assertIsNone(self.comparer.compare(picture(), found_face()))

    def test_labels_around_the_cutoff(self):
        self.assertEqual(face_comparer.SAME_PERSON_CUTOFF, 0.363)
        for score, label in (
            (0.362, "Different person 0.362"),
            (0.363, "Same person 0.363"),
            (0.364, "Same person 0.364"),
        ):
            self.assertEqual(face_comparer.comparison_label(score), label)

    def test_nothing_is_saved_to_disk(self):
        with (
            patch("builtins.open") as open_file,
            patch("pathlib.Path.open") as path_open,
            patch("numpy.save") as save,
            patch("cv2.imwrite") as write_picture,
        ):
            self.comparer.remember(picture(), [found_face()])
            self.comparer.compare(picture(), found_face())
            self.comparer.forget()
        for writer in (open_file, path_open, save, write_picture):
            writer.assert_not_called()


class AppTests(unittest.TestCase):
    def run_app(self, frames, keys=(), opened=True, faces=()):
        """Run main() with a pretend camera, window and models.

        self.texts gets the list of texts drawn on each frame.
        """
        self.camera = MagicMock()
        self.camera.isOpened.return_value = opened
        self.camera.read.side_effect = [(f is not None, f) for f in frames]
        self.comparer = self.make_comparer()
        self.texts = []
        drawn = []

        def show(_name, _picture):
            self.texts.append(drawn.copy())
            drawn.clear()

        output = io.StringIO()
        with (
            patch("main.FaceDetector") as detector,
            patch("main.FaceComparer", return_value=self.comparer),
            patch("main.cv2.VideoCapture", return_value=self.camera),
            patch(
                "face_detector.cv2.putText", side_effect=lambda *a: drawn.append(a[1])
            ),
            patch("main.cv2.imshow", side_effect=show),
            patch("main.cv2.waitKey", side_effect=list(keys)),
            patch("main.cv2.destroyAllWindows") as self.close_windows,
            contextlib.redirect_stdout(output),
        ):
            detector.return_value.detect.return_value = list(faces)
            code = main.main()
        return code, output.getvalue()

    def make_comparer(self):
        """A real FaceComparer with a pretend SFace that always scores 0.9."""
        with tempfile.NamedTemporaryFile(suffix=".onnx") as model:
            with patch("face_comparer.cv2.FaceRecognizerSF.create"):
                comparer = face_comparer.FaceComparer(model.name)
        comparer.sface.feature.return_value = np.ones((1, 128), dtype=np.float32)
        comparer.sface.match.return_value = 0.9
        return comparer

    def assert_cleaned_up(self):
        self.camera.release.assert_called_once()
        self.close_windows.assert_called_once()

    def test_q_quits_and_releases_the_camera(self):
        for key in "qQ":
            with self.subTest(key=key):
                code, output = self.run_app([picture()] * 2, [-1, ord(key)])
                self.assertEqual((code, output), (0, ""))
                self.assert_cleaned_up()

    def test_r_compares_and_c_forgets(self):
        for remember, forget in ("rc", "RC"):
            with self.subTest(key=remember):
                keys = [ord(remember), ord(forget), ord("q")]
                self.run_app([picture()] * 3, keys, faces=[found_face()])
                self.assertEqual(
                    self.texts,
                    [
                        ["0.93"],
                        ["0.93", "Same person 0.900", main.REMEMBERED],
                        ["0.93", main.FORGOTTEN],
                    ],
                )

    def test_every_face_gets_a_label(self):
        faces = [found_face(), found_face(x=700)]
        self.run_app([picture()] * 2, [ord("r"), ord("q")], faces=faces)
        self.assertEqual(self.texts[1].count("Same person 0.900"), 2)

    def test_r_uses_the_picture_without_drawings(self):
        self.run_app([picture()] * 2, [ord("r"), ord("q")], faces=[found_face()])
        for call in self.comparer.sface.alignCrop.call_args_list:
            self.assertTrue((call[0][0] == picture()).all())

    def test_r_without_a_face_shows_a_message(self):
        self.run_app([picture()] * 2, [ord("r"), ord("q")])
        self.assertEqual(self.texts, [[], [main.NO_FACE]])
        self.assertIsNone(self.comparer.remembered)

    def test_message_goes_away(self):
        with patch("main.MESSAGE_SECONDS", 0):
            self.run_app([picture()] * 2, [ord("r"), ord("q")])
        self.assertEqual(self.texts, [[], []])

    def test_missing_sface_message(self):
        output = io.StringIO()
        with (
            patch("main.FaceDetector"),
            patch("main.FaceComparer", lambda: face_comparer.FaceComparer("no.onnx")),
            patch("main.cv2.VideoCapture") as open_camera,
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(main.main(), 1)
        self.assertIn("SFace model not found", output.getvalue())
        self.assertIn("Run: python download_model.py", output.getvalue())
        open_camera.assert_not_called()

    def test_missing_model_message(self):
        output = io.StringIO()
        with (
            patch("main.FaceDetector", lambda: face_detector.FaceDetector("no.onnx")),
            patch("main.cv2.VideoCapture") as open_camera,
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(main.main(), 1)
        self.assertIn("Run: python download_model.py", output.getvalue())
        open_camera.assert_not_called()

    def test_missing_camera_message(self):
        code, output = self.run_app([], opened=False)
        self.assertEqual((code, output.strip()), (1, main.NO_CAMERA))
        self.assert_cleaned_up()

    def test_camera_that_stops_message(self):
        code, output = self.run_app([picture(), None], [-1])
        self.assertEqual((code, output.strip()), (1, main.CAMERA_STOPPED))
        self.assert_cleaned_up()

    def test_black_picture_hint_is_shown_once(self):
        black = [picture(64, 48, brightness=0)] * 70
        code, output = self.run_app(black, [-1] * 69 + [ord("q")])
        self.assertEqual((code, output.count(main.BLACK_PICTURE)), (0, 1))

    def test_no_hint_when_the_first_frame_is_normal(self):
        frames = [picture(64, 48)] + [picture(64, 48, brightness=0)] * 40
        _, output = self.run_app(frames, [-1] * 40 + [ord("q")])
        self.assertEqual(output, "")


class DownloadTests(unittest.TestCase):
    def download(self, data, checksum):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = data
        with patch(
            "download_model.urllib.request.urlopen", return_value=response
        ) as self.urlopen:
            download_model.download_model("https://example.com", self.path, checksum)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "models" / "model.onnx"

    def test_wrong_checksum_is_rejected(self):
        with self.assertRaises(ValueError):
            self.download(b"bad file", "0" * 64)
        self.assertFalse(self.path.exists())

    def test_right_checksum_is_saved(self):
        checksum = download_model.hashlib.sha256(b"good file").hexdigest()
        self.download(b"good file", checksum)
        self.assertEqual(self.path.read_bytes(), b"good file")
        self.download(b"good file", checksum)
        self.urlopen.assert_not_called()  # the second time, it is already there


if __name__ == "__main__":
    unittest.main()
