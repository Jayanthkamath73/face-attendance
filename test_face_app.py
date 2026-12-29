"""Tests that need no camera, no internet and no face photos."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import download_model
import face_detector
import main


def picture(width=1280, height=720, brightness=100):
    return np.full((height, width, 3), brightness, dtype=np.uint8)


def yunet_face(x, y, width, height, score):
    """One YuNet row: box, 10 landmark numbers, then the score."""
    return [x, y, width, height] + [0] * 10 + [score]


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
        one = [(200, 100, 160, 180, 0.934)]
        several = one + [(600, 300, 100, 120, 0.81)]
        for faces, labels in ((one, ["0.93"]), (several, ["0.93", "0.81"])):
            with self.subTest(count=len(faces)):
                frame = picture()
                with patch(
                    "face_detector.cv2.putText", wraps=face_detector.cv2.putText
                ) as put_text:
                    face_detector.draw_faces(frame, faces)
                self.assertEqual([c[0][1] for c in put_text.call_args_list], labels)
                for x, y, width, height, _ in faces:
                    self.assertEqual(tuple(frame[y, x]), face_detector.GREEN)
                    self.assertEqual(
                        tuple(frame[y + height, x + width]), face_detector.GREEN
                    )


class AppTests(unittest.TestCase):
    def run_app(self, frames, keys=(), opened=True):
        """Run main() with a pretend camera, window and detector."""
        self.camera = MagicMock()
        self.camera.isOpened.return_value = opened
        self.camera.read.side_effect = [(f is not None, f) for f in frames]
        output = io.StringIO()
        with (
            patch("main.FaceDetector") as detector,
            patch("main.cv2.VideoCapture", return_value=self.camera),
            patch("main.cv2.imshow"),
            patch("main.cv2.waitKey", side_effect=list(keys)),
            patch("main.cv2.destroyAllWindows") as self.close_windows,
            contextlib.redirect_stdout(output),
        ):
            detector.return_value.detect.return_value = []
            code = main.main()
        return code, output.getvalue()

    def assert_cleaned_up(self):
        self.camera.release.assert_called_once()
        self.close_windows.assert_called_once()

    def test_q_quits_and_releases_the_camera(self):
        for key in "qQ":
            with self.subTest(key=key):
                code, output = self.run_app([picture()] * 2, [-1, ord(key)])
                self.assertEqual((code, output), (0, ""))
                self.assert_cleaned_up()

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
        with (
            patch("download_model.urllib.request.urlopen", return_value=response),
            patch("download_model.MODEL_SHA256", checksum),
        ):
            download_model.download_model(self.path)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "models" / "yunet.onnx"

    def test_wrong_checksum_is_rejected(self):
        with self.assertRaises(ValueError):
            self.download(b"bad file", "0" * 64)
        self.assertFalse(self.path.exists())

    def test_right_checksum_is_saved(self):
        checksum = download_model.hashlib.sha256(b"good file").hexdigest()
        self.download(b"good file", checksum)
        self.assertEqual(self.path.read_bytes(), b"good file")


if __name__ == "__main__":
    unittest.main()
