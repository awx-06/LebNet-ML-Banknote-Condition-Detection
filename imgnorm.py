"""Capture normalisation - shared by every path that produces a crop.

The damaged INR set is uniformly 1280x768; the clean INR set runs up to
4160x2340. Those two sets are separable on RESIZE HISTORY ALONE, without ever
looking at damage, so a classifier can score a perfect AUROC by reading the
dataset's fingerprint instead of its creases.

Every crop is therefore squeezed through one common lossy bottleneck -
downsample, fixed-quality JPEG, upsample - so a 4160px original and a 1280px
original arrive at the model having survived the same information loss.

This NARROWS the confound, it does not remove it. Measure what survives with
03b_confound_probe.py and report that number.
"""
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
