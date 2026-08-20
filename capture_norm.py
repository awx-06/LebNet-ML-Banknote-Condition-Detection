import cv2
from config import NOTE_W, NOTE_H, NORMALISE_CAPTURE, NORM_BOTTLENECK, NORM_JPEG_Q


def normalise_capture(img):
    if not NORMALISE_CAPTURE:
        return img
    small = cv2.resize(img, NORM_BOTTLENECK, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, NORM_JPEG_Q])
    if ok:
        small = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.resize(small, (NOTE_W, NOTE_H), interpolation=cv2.INTER_CUBIC)
