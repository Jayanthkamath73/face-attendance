"""Download YuNet and SFace from OpenCV's official model repository (OpenCV Zoo)."""

import hashlib
import sys
import urllib.request

import face_comparer
import face_detector

# The normal raw GitHub link only returns a small pointer file, so use "media".
ZOO_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"

# Name, web address, where to save it, official SHA-256 checksum
MODELS = [
    (
        "YuNet",
        ZOO_URL + "face_detection_yunet/face_detection_yunet_2026may.onnx",
        face_detector.MODEL_PATH,
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    ),
    (
        "SFace",
        ZOO_URL + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        face_comparer.MODEL_PATH,
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
]


def matches(data, checksum):
    return hashlib.sha256(data).hexdigest() == checksum


def download_model(url, path, checksum):
    """Save the model only if it matches the official checksum."""
    if path.is_file() and matches(path.read_bytes(), checksum):
        return  # already downloaded
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read()
    if not matches(data, checksum):
        raise ValueError("the file does not match the official checksum")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main():
    for name, url, path, checksum in MODELS:
        try:
            download_model(url, path, checksum)
        except (OSError, ValueError) as error:
            print(f"Could not download {name}: {error}")
            return 1
        print(f"{name} is ready at {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
