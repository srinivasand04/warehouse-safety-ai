"""STAGED near miss inside the warehouse video: a parked forklift is made to drive.

    python scripts/make_staged_video.py      # -> DATA_DIR/processed/staged/Staged_NearMiss.mp4

Why: no forklift in the NVIDIA clips ever moves, so they hold no near miss. Here the pixels of the
parked forklift are cut out and moved over the floor, with the right size for the distance, towards
a person who walks there in the original clip. The result is an ordinary video file. Detection,
tracking and forecast then run on it like on any other camera, and know nothing about the staging.

Steps: empty hall (median of the clip) -> cut out the forklift, fill the hole -> each frame:
hall + person from the original clip + forklift at its new place. Needs ffmpeg (H.264).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.config import get_settings

logger = logging.getLogger("make_staged_video")

SCENE = "raw/smartspaces/Warehouse_001"
CAMERA = "Camera_0025"
OUT = "processed/staged/Staged_NearMiss.mp4"
FPS = 30
W, H = 1920, 1080

# --- the forklift in the picture (px) and what it does (s, m/s, m/s^2)
TRUCK = (340, 345, 880, 815)  # x1, y1, x2, y2 with a margin
WHEELS = ((540, 750), (730, 681))  # rear, front: where they touch the floor -> driving direction
# fmt: off
OUTLINE = (
    (417, 383),
    (507, 378),
    (557, 374),
    (655, 381),
    (671, 396),
    (740, 397),
    (744, 535),
    (780, 548),
    (784, 678),
    (853, 657),
    (856, 662),
    (782, 692),
    (766, 698),
    (750, 722),
    (728, 732),
    (707, 722),
    (690, 718),
    (595, 750),
    (582, 776),
    (550, 792),
    (525, 783),
    (511, 767),
    (486, 770),
    (411, 760),
    (384, 745),
    (375, 637),
    (378, 599),
    (387, 587),
    (411, 583),
    (408, 424),
    (415, 403),
    (423, 396),
)
WINDOWS = (
    (
        (425, 424),
        (438, 398),
        (465, 397),
        (466, 408),
        (487, 408),
        (489, 399),
        (525, 402),
        (537, 435),
        (537, 545),
        (521, 522),
        (472, 516),
        (482, 582),
        (428, 582),
    ),
    (
        (570, 403),
        (590, 396),
        (628, 396),
        (637, 449),
        (640, 505),
        (607, 500),
        (592, 488),
        (572, 492),
        (558, 444),
        (569, 439),
    ),
    ((746, 558), (765, 558), (765, 580), (746, 578)),
    ((746, 604), (763, 607), (763, 623), (746, 612)),
)  # see-through
# fmt: on
STAGE = (300, 300, 1400, 900)  # x1, y1, x2, y2: the forklift never leaves this part
SHADOW = ((365, 830), (720, 830), (900, 670))
FILL_SHIFT = (505, -18)  # free floor and wall, copied over the place where it stood
START_S, SPEED, ACCEL, BRAKE_AT_S, BRAKE = (
    2.88,
    1.8,
    1.1,
    6.2,
    4.0,
)  # brakes after the alarm (5.9 s)


@dataclass(frozen=True)
class Cut:
    """Part of the original clip in which the person is not hidden by anybody."""

    src_s: float
    dst_s: float
    length_s: float


# The person waits (4.5 s), then walks across the forklift's way.
CUTS = (Cut(163.2, 0.0, 4.5), Cut(168.75, 4.5, 3.35))
PERSON_BOX = {  # src second -> box, read from the tracker; in between it is interpolated
    163.0: (1062, 360, 1116, 545),
    168.7: (1062, 360, 1116, 545),
    169.33: (1084, 368, 1154, 548),
    170.67: (1122, 378, 1202, 588),
    172.0: (1180, 390, 1263, 622),
    172.5: (1200, 392, 1290, 645),
}


def travelled(t: float) -> float:
    """Meters driven at clip time t: speed up, drive, brake hard."""
    t_acc = SPEED / ACCEL
    a = np.clip(t - START_S, 0, t_acc)
    c = np.clip(t - START_S - t_acc, 0, BRAKE_AT_S - START_S - t_acc)
    b = np.clip(t - BRAKE_AT_S, 0, SPEED / BRAKE)
    return float(ACCEL * a * a / 2 + SPEED * c + SPEED * b - BRAKE * b * b / 2)


class Camera:
    def __init__(self, calibration: Path, sensor_id: str) -> None:
        sensors = json.loads(calibration.read_text(encoding="utf-8"))["sensors"]
        s = next(x for x in sensors if x["id"] == sensor_id)
        self.k = np.array(s["intrinsicMatrix"], float)
        self.e = np.array(s["extrinsicMatrix"], float)[:3]

    def pixel(self, xy: np.ndarray) -> tuple[np.ndarray, float]:
        """Floor point (m) -> (picture position, distance along the viewing direction)."""
        p = self.k @ self.e @ np.array([*xy, 0.0, 1.0])
        return p[:2] / p[2], float((self.e @ np.array([*xy, 0.0, 1.0]))[2])

    def floor(self, uv: tuple[float, float]) -> np.ndarray:
        h = np.linalg.inv(self.k @ self.e[:, [0, 1, 3]]) @ np.array([*uv, 1.0])
        return h[:2] / h[2]


def empty_hall(cap: cv2.VideoCapture, samples: int = 41) -> np.ndarray:
    """Median over the clip: everybody who moves disappears."""
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * n // samples)
        ok, f = cap.read()
        if ok:
            frames.append(f)
    rows = [np.median([f[y : y + 120] for f in frames], axis=0) for y in range(0, H, 120)]
    return np.concatenate(rows).astype(np.uint8)


def cut_out_truck(hall: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(hall without the forklift, opacity of the forklift 0..1 for the TRUCK area)."""
    x1, y1, x2, y2 = TRUCK
    solid = np.zeros((H, W), np.uint8)
    cv2.fillPoly(solid, [np.array(OUTLINE)], 255)
    cv2.fillPoly(solid, [np.array(w) for w in WINDOWS], 0)
    # The hole also takes the forklift's shadow and its reflection in the floor.
    hole = np.zeros((H, W), np.uint8)
    cv2.fillPoly(hole, [cv2.convexHull(np.array([*OUTLINE, *SHADOW]))], 255)
    hole = cv2.dilate(hole, np.ones((21, 21)))
    dx, dy = FILL_SHIFT
    move = np.array([[1, 0, -dx], [0, 1, -dy]], np.float32)
    fill = cv2.warpAffine(hall, move, (W, H), borderMode=cv2.BORDER_REPLICATE)
    x, y, w, h = cv2.boundingRect(hole)
    clean = cv2.seamlessClone(fill, hall, hole, (x + w // 2, y + h // 2), cv2.NORMAL_CLONE)
    alpha = cv2.GaussianBlur(solid.astype(np.float32) / 255, (0, 0), 0.9)
    return clean, alpha[y1:y2, x1:x2]


def paste_person(out: np.ndarray, src: np.ndarray, hall: np.ndarray, src_s: float) -> None:
    """Copy what differs from the empty hall inside the person's box."""
    keys = sorted(PERSON_BOX)
    box = [np.interp(src_s, keys, [PERSON_BOX[k][i] for k in keys]) for i in range(4)]
    x1, y1, x2, y2 = (round(v) for v in (box[0] - 8, box[1] - 8, box[2] + 8, box[3] + 10))
    a, b = src[y1:y2, x1:x2], hall[y1:y2, x1:x2]
    diff = cv2.GaussianBlur(cv2.absdiff(a, b).max(axis=2).astype(np.float32), (0, 0), 1.0)
    seen = cv2.morphologyEx((diff > 14).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9)))
    alpha = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 1.0)[..., None]
    out[y1:y2, x1:x2] = (a * alpha + out[y1:y2, x1:x2] * (1 - alpha)).astype(np.uint8)


def paste_truck(
    out: np.ndarray, sprite: np.ndarray, alpha: np.ndarray, m: np.ndarray, footprint: np.ndarray
) -> None:
    x1, y1, x2, y2 = STAGE  # everything outside stays as it is, which saves a lot of time
    size = (x2 - x1, y2 - y1)
    m = m - np.array([[0, 0, x1], [0, 0, y1]])
    shadow = np.zeros(size[::-1], np.float32)
    cv2.fillConvexPoly(shadow, (footprint - (x1, y1)).astype(np.int32), 1.0)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 11)[..., None] * 0.7
    s = cv2.warpAffine(sprite, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(alpha, m, size, flags=cv2.INTER_LINEAR)[..., None]
    part = out[y1:y2, x1:x2]
    part[:] = (part * (1 - shadow) * (1 - a) + s * a).astype(np.uint8)


def frames(cap: cv2.VideoCapture, cam: Camera) -> Iterator[np.ndarray]:
    hall = empty_hall(cap)
    clean, alpha = cut_out_truck(hall)
    x1, y1, x2, y2 = TRUCK
    sprite = hall[y1:y2, x1:x2]
    rear, front = (cam.floor(w) for w in WHEELS)
    ahead = (front - rear) / np.linalg.norm(front - rear)
    side = np.array([-ahead[1], ahead[0]])  # the far side: the wheels in view are the near ones
    if cam.pixel(rear + side)[1] < cam.pixel(rear)[1]:
        side = -side
    logger.info("Forklift from (%.1f, %.1f) m, direction (%.2f, %.2f)", *rear, *ahead)
    anchor_px, z0 = cam.pixel((rear + front) / 2)
    for cut in CUTS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(cut.src_s * FPS))
        for i in range(round(cut.length_s * FPS)):
            ok, src = cap.read()
            if not ok:
                raise RuntimeError("The clip ended too early")
            d = travelled(cut.dst_s + i / FPS) * ahead
            at, z = cam.pixel((rear + front) / 2 + d)
            k = z0 / z
            m = np.array(
                [
                    [k, 0, at[0] - k * (anchor_px[0] - x1)],
                    [0, k, at[1] - k * (anchor_px[1] - y1)],
                ]
            )
            corners = [rear, front, front + side * 1.0, rear + side * 1.0]
            footprint = np.array([cam.pixel(c + d)[0] for c in corners])
            out = clean.copy()
            paste_person(out, src, hall, cut.src_s + i / FPS)
            paste_truck(out, sprite, alpha, m, footprint)
            yield out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = get_settings().data_path
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        logger.error("ffmpeg not found: install it (winget install ffmpeg) and try again")
        return 1
    video, calibration = root / SCENE / f"{CAMERA}.mp4", root / SCENE / "calibration.json"
    if not video.exists() or not calibration.exists():
        logger.error("Clip or calibration missing in %s", root / SCENE)
        return 1
    target = root / OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    raw = ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    h264 = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-g", "15"]
    cmd = [ffmpeg, "-y", "-v", "error", *raw, *h264, "-movflags", "+faststart", str(target)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        assert enc.stdin is not None
        for f in frames(cap, Camera(calibration, CAMERA)):
            enc.stdin.write(f.tobytes())
    cap.release()
    if enc.returncode:
        logger.error("ffmpeg failed")
        return 1
    logger.info("Staged video written to %s", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
