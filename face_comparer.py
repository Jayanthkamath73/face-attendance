"""Compare faces with SFace. The remembered face is kept in memory only."""

from pathlib import Path

import cv2
import numpy as np

# Settings you can change
SAME_PERSON_CUTOFF = 0.363  # OpenCV's cosine cut-off: higher is stricter

MODEL_PATH = Path(__file__).parent / "models" / "face_recognition_sface_2021dec.onnx"


class FaceComparer:
    def __init__(self, model_path=MODEL_PATH):
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                "SFace model not found. Run: python download_model.py"
            )
        self.sface = cv2.FaceRecognizerSF.create(str(model_path), "")
        self.remembered = None  # face numbers: never save or print these

    def remember(self, frame, faces):
        """Remember the largest face. Return False if there is no face."""
        if not faces:
            return False
        largest = max(faces, key=lambda face: face[2] * face[3])
        self.remembered = self.face_numbers(frame, largest)
        return True

    def forget(self):
        self.remembered = None

    def compare(self, frame, face):
        """Return the similarity score, or None if no face is remembered."""
        if self.remembered is None:
            return None
        return self.sface.match(
            self.remembered,
            self.face_numbers(frame, face),
            cv2.FaceRecognizerSF_FR_COSINE,
        )

    def face_numbers(self, frame, face):
        """Line up one face and turn it into SFace's numbers."""
        x, y, width, height, score, landmarks = face
        row = np.array([[x, y, width, height, *landmarks, score]], dtype=np.float32)
        return self.sface.feature(self.sface.alignCrop(frame, row)).copy()


def comparison_label(similarity):
    """Return the words to show for a similarity score."""
    same = similarity >= SAME_PERSON_CUTOFF
    return f"{'Same' if same else 'Different'} person {similarity:.3f}"
