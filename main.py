"""Show the webcam with a box and score on each face, and compare faces.

Press R to remember the largest face, C to forget it and Q to quit.
"""

import sys
import time

import cv2

from face_comparer import FaceComparer, comparison_label
from face_detector import FaceDetector, draw_faces, draw_text

# Settings you can change
CAMERA_NUMBER = 0  # try 1 if the wrong camera opens

WINDOW_NAME = "Faces - R: remember, C: forget, Q: quit"
MESSAGE_SECONDS = 2
BLACK_FRAMES_BEFORE_HINT = 30
BLACK_BRIGHTNESS = 5  # average brightness, from 0 to 255

NO_CAMERA = (
    "Could not open the webcam. Check it is connected and allowed in "
    "System Settings > Privacy & Security > Camera."
)
CAMERA_STOPPED = "The webcam stopped sending pictures."
BLACK_PICTURE = (
    "The picture is black. Check camera permission and that the lens is not covered."
)
NO_FACE = "No face found. Look at the camera and press R again."
REMEMBERED = "Face remembered"
FORGOTTEN = "Face forgotten"


def show_faces(camera, detector, comparer):
    """Show frames until Q is pressed. Return False if the camera stops."""
    black_frames = 0
    only_black_so_far = True
    message = ""
    message_ends = 0

    while True:
        ok, frame = camera.read()
        if not ok:
            print(CAMERA_STOPPED)
            return False

        if only_black_so_far:
            if frame.mean() < BLACK_BRIGHTNESS:
                black_frames += 1
                if black_frames == BLACK_FRAMES_BEFORE_HINT:
                    print(BLACK_PICTURE)
            else:
                only_black_so_far = False

        faces = detector.detect(frame)
        labels = []
        if comparer.remembered is not None:
            labels = [comparison_label(comparer.compare(frame, f)) for f in faces]

        shown = frame.copy()  # keep frame clean, so R never sees our drawings
        draw_faces(shown, faces, labels)
        if time.monotonic() < message_ends:
            draw_text(shown, message, 10, 30)
        cv2.imshow(WINDOW_NAME, shown)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            return True
        if key in (ord("r"), ord("R")):
            message = REMEMBERED if comparer.remember(frame, faces) else NO_FACE
            message_ends = time.monotonic() + MESSAGE_SECONDS
        elif key in (ord("c"), ord("C")):
            comparer.forget()
            message = FORGOTTEN
            message_ends = time.monotonic() + MESSAGE_SECONDS


def main():
    """Return 0 after a normal quit, or 1 after a problem."""
    try:
        detector = FaceDetector()
        comparer = FaceComparer()
    except FileNotFoundError as error:
        print(error)
        return 1

    camera = cv2.VideoCapture(CAMERA_NUMBER)
    try:
        if not camera.isOpened():
            print(NO_CAMERA)
            return 1
        return 0 if show_faces(camera, detector, comparer) else 1
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
