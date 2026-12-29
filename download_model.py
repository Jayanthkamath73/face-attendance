"""Download YuNet from OpenCV's official model repository (OpenCV Zoo)."""

import hashlib
import sys
import urllib.request

from face_detector import MODEL_PATH

# The normal raw GitHub link only returns a small pointer file, so use "media".
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2026may.onnx"
)
MODEL_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"


def download_model(path=MODEL_PATH):
    """Save the model only if it matches the official checksum."""
    with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("the file does not match the official checksum")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main():
    try:
        download_model()
    except (OSError, ValueError) as error:
        print(f"Could not download YuNet: {error}")
        return 1
    print(f"YuNet saved to {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
