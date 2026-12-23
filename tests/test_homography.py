"""Ground-plane homography: synthetic camera with a known answer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vision.geometry.homography import FloorMap, GroundPlane, camera_floor_position


def _synthetic_camera() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pinhole camera 3 m high at world (0, -5), looking along +y and tilted 30° down."""
    k = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    tilt = np.deg2rad(30)
    # world -> camera rotation: camera x = world x, camera z ~ forward (+y, down), camera y ~ down
    r = np.array(
        [
            [1, 0, 0],
            [0, -np.sin(tilt), -np.cos(tilt)],
            [0, np.cos(tilt), -np.sin(tilt)],
        ]
    )
    c = np.array([0.0, -5.0, 3.0])
    t = -r @ c
    e = np.hstack([r, t[:, None]])
    h = k @ e[:, [0, 1, 3]]  # floor plane z = 0
    return k, e, h


def _project(k: np.ndarray, e: np.ndarray, world_xy: np.ndarray) -> np.ndarray:
    pts = np.hstack([world_xy, np.zeros((len(world_xy), 1)), np.ones((len(world_xy), 1))])
    p = (k @ e @ pts.T).T
    return p[:, :2] / p[:, 2:3]


FLOOR = np.array([[-2.0, 0.0], [2.0, 0.0], [2.0, 6.0], [-2.0, 6.0], [0.5, 3.0], [-1.0, 4.5]])


def test_roundtrip_world_image_world() -> None:
    k, e, h = _synthetic_camera()
    gp = GroundPlane(h)
    img = gp.world_to_image(FLOOR)
    np.testing.assert_allclose(img, _project(k, e, FLOOR), atol=1e-6)
    np.testing.assert_allclose(gp.image_to_world(img), FLOOR, atol=1e-6)


def test_from_four_correspondences_recovers_true_mapping() -> None:
    k, e, _ = _synthetic_camera()
    img = _project(k, e, FLOOR)
    gp = GroundPlane.from_correspondences(img[:4], FLOOR[:4])
    # Points NOT used for fitting must still map correctly.
    np.testing.assert_allclose(gp.image_to_world(img[4:]), FLOOR[4:], atol=1e-4)
    assert gp.reprojection_error_m(img, FLOOR) < 1e-4


def test_ransac_rejects_a_badly_clicked_point() -> None:
    k, e, _ = _synthetic_camera()
    img = _project(k, e, FLOOR)
    img_noisy = img.copy()
    img_noisy[5] += [80, -60]  # one mis-click
    gp = GroundPlane.from_correspondences(img_noisy, FLOOR)
    np.testing.assert_allclose(gp.image_to_world(img[:5]), FLOOR[:5], atol=1e-3)


def test_horizon_points_are_not_floor() -> None:
    _, _, h = _synthetic_camera()
    gp = GroundPlane(h)
    floor_px = gp.world_to_image(FLOOR)
    assert gp.is_on_floor_side(floor_px).all()
    # Horizon row = cy - f*tan(30°) = 540 - 577 = -37 px: row 0 is still floor, row -200 is sky.
    assert gp.is_on_floor_side([[960, 0]]).all()
    assert not gp.is_on_floor_side([[960, -200]]).any()


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        GroundPlane(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        GroundPlane.from_correspondences([[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 1], [2, 2]])


def test_camera_position_from_extrinsics() -> None:
    _, e, _ = _synthetic_camera()
    np.testing.assert_allclose(camera_floor_position(e), [0.0, -5.0, 3.0], atol=1e-9)


def test_nvidia_calibration_loader(tmp_path: Path) -> None:
    _, e, h = _synthetic_camera()
    cal = {
        "calibrationType": "cartesian",
        "sensors": [
            {
                "id": "Camera_0007",
                "homography": h.tolist(),
                "extrinsicMatrix": e.tolist(),
                "scaleFactor": 20.0,
                "translationToGlobalCoordinates": {"x": 10.0, "y": 5.0},
            }
        ],
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(cal))

    gp = GroundPlane.from_nvidia_calibration(path, "Camera_0007")
    np.testing.assert_allclose(gp.image_to_world(gp.world_to_image(FLOOR)), FLOOR, atol=1e-6)
    with pytest.raises(KeyError):
        GroundPlane.from_nvidia_calibration(path, "Camera_9999")

    fm = FloorMap.from_nvidia_calibration(path, "Camera_0007", tmp_path / "map.png")
    np.testing.assert_allclose(
        fm.world_to_map([[0.0, 0.0], [1.0, 2.0]], 300), [[200, 200], [220, 160]]
    )
    assert fm.extent_m(400, 300) == (-10.0, 10.0, -5.0, 10.0)


def test_jacobian_matches_scale_and_grows_with_distance() -> None:
    gp_flat = GroundPlane(np.diag([50.0, 50.0, 1.0]))  # 50 px per meter everywhere
    np.testing.assert_allclose(
        gp_flat.jacobian_image_to_world([[100, 100]])[0], np.eye(2) / 50.0, atol=1e-9
    )
    _, _, h = _synthetic_camera()
    gp = GroundPlane(h)
    near, far = gp.world_to_image([[0.0, 0.0], [0.0, 6.0]])
    j_near, j_far = gp.jacobian_image_to_world([near, far])
    # One pixel covers more floor far away (perspective).
    assert abs(np.linalg.det(j_far)) > 2 * abs(np.linalg.det(j_near))
