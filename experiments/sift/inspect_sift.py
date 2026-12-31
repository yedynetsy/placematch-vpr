"""Draw SIFT keypoints on Gardens Point frame day_right/Image076.jpg."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2

from placelens_vpr.datasets import GardensPointDataset
from placelens_vpr.methods.sift import extract_sift


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=project_root / "data/gardens_point")
    parser.add_argument("--output", type=Path,
                        default=project_root / "outputs/sift/sift_day_right_Image076.jpg")
    args = parser.parse_args()

    dataset = GardensPointDataset(args.dataset_root)
    image_rgb = dataset.load_image("day_right", 76)
    start = perf_counter()
    keypoints, descriptors = extract_sift(image_rgb)
    extraction_ms = (perf_counter() - start) * 1000

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    preview = cv2.drawKeypoints(image_bgr, keypoints, None, color=(40, 240, 80))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), preview):
        raise OSError(f"Could not save the preview: {args.output}")

    print(f"Image: day_right/Image076.jpg ({image_rgb.shape[1]} × {image_rgb.shape[0]})")
    print(f"OpenCV: {cv2.__version__}; CPU; {cv2.getNumThreads()} OpenCV threads")
    print(f"Keypoints: {len(keypoints)}")
    print(f"Descriptor shape: {descriptors.shape}")
    print(f"Descriptor dtype: {descriptors.dtype}")
    print(f"Extraction: {extraction_ms:.2f} ms (grayscale conversion and SIFT)")
    print(f"Descriptor memory: {descriptors.nbytes:,} bytes ({descriptors.nbytes / 1024:.1f} KiB)")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
