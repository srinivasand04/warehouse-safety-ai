"""The newest pictures of live cameras, in memory only: camera footage is never written to disk."""

from __future__ import annotations

from collections import OrderedDict

MAX_BYTES = 5_000_000  # one picture
JPEG_START = b"\xff\xd8"


class PictureStore:
    """Keeps the last `keep` pictures per camera, so the picture fits its boxes exactly."""

    def __init__(self, keep: int = 100) -> None:
        self.keep = keep
        self._cams: dict[str, OrderedDict[tuple[str, int], bytes]] = {}

    def put(self, camera_id: str, run_id: str, frame: int, jpeg: bytes) -> None:
        if not jpeg.startswith(JPEG_START) or len(jpeg) > MAX_BYTES:
            raise ValueError("not a JPEG, or too large")
        cam = self._cams.setdefault(camera_id, OrderedDict())
        cam[(run_id, frame)] = jpeg
        while len(cam) > self.keep:
            cam.popitem(last=False)

    def get(self, camera_id: str, run_id: str, frame: int) -> bytes | None:
        return self._cams.get(camera_id, {}).get((run_id, frame))
