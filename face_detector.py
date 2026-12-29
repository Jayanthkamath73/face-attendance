"""Find faces in a picture with YuNet and draw boxes around them."""

from pathlib import Path

import cv2

# Settings you can change
MIN_SCORE = 0.8  # 0 to 1: higher means fewer but surer faces
DETECTION_WIDTH = 640  # wider frames are shrunk to this before detection

MODEL_PATH = Path(__file__).parent / "models" / "face_detection_yunet_2026may.onnx"
GREEN = (0, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SIZE = 0.8


class FaceDetector:
    def __init__(self, model_path=MODEL_PATH):
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                "YuNet model not found. Run: python download_model.py"
            )
        self.yunet = cv2.FaceDetectorYN.create(
            str(model_path), "", (DETECTION_WIDTH, DETECTION_WIDTH), MIN_SCORE
        )

    def detect(self, frame):
        """Return (x, y, width, height, score, landmarks) for each face.

        Landmarks are x, y pairs for the eyes, nose and mouth corners.
        Everything is in frame pixels.
        """
        small = shrink(frame)
        small_height, small_width = small.shape[:2]
        self.yunet.setInputSize((small_width, small_height))
        _, faces = self.yunet.detect(small)
        if faces is None:
            return []

        height, width = frame.shape[:2]
        scale_x = width / small_width
        scale_y = height / small_height
        return [
            (
                round(float(face[0]) * scale_x),
                round(float(face[1]) * scale_y),
                round(float(face[2]) * scale_x),
                round(float(face[3]) * scale_y),
                float(face[-1]),  # YuNet puts the score last
                tuple(
                    float(value) * (scale_x if index % 2 == 0 else scale_y)
                    for index, value in enumerate(face[4:14])
                ),
            )
            for face in faces
        ]


def shrink(frame):
    """Shrink a wide frame to DETECTION_WIDTH, keeping its shape."""
    height, width = frame.shape[:2]
    if width <= DETECTION_WIDTH:
        return frame
    new_height = max(1, round(height * DETECTION_WIDTH / width))
    return cv2.resize(
        frame, (DETECTION_WIDTH, new_height), interpolation=cv2.INTER_AREA
    )


def draw_faces(frame, faces, labels=()):
    """Draw a box and score for each face, and its label below if there is one."""
    for x, y, width, height, score, _ in faces:
        cv2.rectangle(frame, (x, y), (x + width, y + height), GREEN, 2)
        draw_text(frame, f"{score:.2f}", x, y - 10)
    for (x, y, _, height, _, _), label in zip(faces, labels):
        draw_text(frame, label, x, y + height + 30)


def draw_text(frame, text, x, y):
    """Write text, moved if needed to keep it inside the picture."""
    (text_width, _), _ = cv2.getTextSize(text, FONT, TEXT_SIZE, 2)
    x = max(0, min(x, frame.shape[1] - text_width))
    y = max(25, min(y, frame.shape[0] - 10))
    cv2.putText(frame, text, (x, y), FONT, TEXT_SIZE, GREEN, 2)
