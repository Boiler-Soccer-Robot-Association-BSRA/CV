"""Tests for scripts/make_practice_files.py: the files it writes must be
usable by projection and the perception pipeline as-is."""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

spec = importlib.util.spec_from_file_location(
    "make_practice_files", REPO_ROOT / "scripts" / "make_practice_files.py"
)
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

projection_spec = importlib.util.spec_from_file_location(
    "projection", REPO_ROOT / "integration-team" / "geometry" / "projection.py"
)
projection = importlib.util.module_from_spec(projection_spec)
projection_spec.loader.exec_module(projection)


def test_writes_a_camera_file_projection_loads_and_full_size_frames(tmp_path):
    source = tmp_path / "test_frames"
    source.mkdir()
    for i in range(10):
        cv2.imwrite(str(source / f"{i:02d}.jpg"), np.full((480, 640, 3), i * 20, np.uint8))

    out = tmp_path / "practice"
    assert practice.main(["--from", str(source), "--count", "4", "--out", str(out)]) == 0

    params = projection.load_camera_params(out / "example_camera.yaml")
    assert params.resolution == (practice.WIDTH, practice.HEIGHT)
    assert projection.pixel_to_ground(960, 900, params).x > 0  # below the horizon, ahead

    frames = sorted((out / "frames").glob("*.png"))
    assert len(frames) == 4
    assert cv2.imread(str(frames[0])).shape == (practice.HEIGHT, practice.WIDTH, 3)


def test_falls_back_to_the_sample_photo_without_a_dataset(tmp_path):
    out = tmp_path / "practice"
    assert practice.main(["--from", str(tmp_path / "missing"), "--out", str(out)]) == 0
    assert len(list((out / "frames").glob("*.png"))) == 1


def test_rerunning_replaces_old_frames(tmp_path):
    out = tmp_path / "practice"
    stale = out / "frames" / "frame_099.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"")
    practice.main(["--from", str(tmp_path / "missing"), "--out", str(out)])
    assert not stale.exists()
