"""Show the webcam with a box and score on each face. Press Q to quit."""

import sys

import cv2

from face_detector import FaceDetector, draw_faces

# Settings you can change
CAMERA_NUMBER = 0  # try 1 if the wrong camera opens

WINDOW_NAME = "Faces - press Q to quit"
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


def show_faces(camera, detector):
    """Show frames until Q is pressed. Return False if the camera stops."""
    black_frames = 0
    only_black_so_far = True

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

        draw_faces(frame, detector.detect(frame))
        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            return True


def main():
    """Return 0 after a normal quit, or 1 after a problem."""
    try:
        detector = FaceDetector()
    except FileNotFoundError as error:
        print(error)
        return 1

    camera = cv2.VideoCapture(CAMERA_NUMBER)
    try:
        if not camera.isOpened():
            print(NO_CAMERA)
            return 1
        return 0 if show_faces(camera, detector) else 1
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
