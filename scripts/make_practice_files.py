"""Make practice files for running the pipeline before the real camera is
calibrated (testing-deployment-team/docs/reproduction_guide.md, Parts 8-9).

    python scripts/make_practice_files.py

Writes to detection-team/runs/practice/ (gitignored, so nothing here gets
committed by accident):

- example_camera.yaml: a made-up camera, 0.5 m high and tilted 20 degrees
  down, in the format calibrate.py writes plus the mount section
  projection needs. The positions it gives are only examples.
- frames/: test frames resized to that camera's 1920x1200, because the
  perception node refuses frames that aren't the calibrated size. Taken
  from data-team's test split if you've built it (Part 4 of the guide),
  otherwise the one sample photo in the repo.

Pass these to pipeline.py's --source/--params, or to the ROS 2 nodes'
source/camera_params parameters.
"""

import argparse
import sys
from pathlib import Path

import cv2
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "detection-team" / "runs" / "practice"
TEST_FRAMES = REPO_ROOT / "data-team" / "datasets" / "multiclass_r180" / "images" / "test"
SAMPLE_PHOTO = REPO_ROOT / "detection-team" / "training" / "test-images" / "street_test.jpg"
WIDTH, HEIGHT = 1920, 1200
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

EXAMPLE_CAMERA = {
    "resolution": {"width": WIDTH, "height": HEIGHT},
    "camera_matrix": [[700.0, 0.0, WIDTH / 2], [0.0, 700.0, HEIGHT / 2], [0.0, 0.0, 1.0]],
    "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
    "mount": {"height_m": 0.5, "pitch_deg": 20.0},
}


def source_images(folder: Path, count: int) -> list[Path]:
    """Up to `count` images spread evenly through `folder`, or the sample photo."""
    if folder.is_dir():
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if images:
            step = max(1, len(images) // count)
            return images[::step][:count]
    return [SAMPLE_PHOTO]


def make_practice_files(out: Path, sources: list[Path]) -> int:
    """Write example_camera.yaml and the resized frames; returns the frame count."""
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("*.png"):
        old.unlink()
    (out / "example_camera.yaml").write_text(yaml.safe_dump(EXAMPLE_CAMERA, sort_keys=False))
    written = 0
    for i, path in enumerate(sources):
        image = cv2.imread(str(path))
        if image is None:
            print(f"  skipped {path.name}: could not read it")
            continue
        cv2.imwrite(str(frames / f"frame_{i:03d}.png"), cv2.resize(image, (WIDTH, HEIGHT)))
        written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--count", type=int, default=30, help="How many frames (default 30).")
    parser.add_argument("--from", dest="source", type=Path, default=TEST_FRAMES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    sources = source_images(args.source, args.count)
    written = make_practice_files(args.out, sources)
    if not written:
        print("No frames written.", file=sys.stderr)
        return 1
    origin = "the sample photo" if sources == [SAMPLE_PHOTO] else str(args.source)
    print(f"Wrote {written} frame(s) from {origin} and example_camera.yaml to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
