"""Compare ORB match counts on the Gardens Point development experiments."""

import argparse
from functools import cache, partial
from pathlib import Path
from time import perf_counter

import cv2

from placelens_vpr.datasets import GardensPointDataset
from placelens_vpr.metrics import recall_at_k
from placelens_vpr.orb import (
    extract_orb,
    geometric_inliers,
    match_orb,
    match_orb_ratio,
)
from placelens_vpr.splits import DEVELOPMENT_QUERY_INDICES


# Each pair is (query sequence, reference sequence).
EXPERIMENTS = {
    "E1": ("day_left", "day_right"),
    "E2": ("night_right", "day_right"),
    "E3": ("night_right", "day_left"),
}


def rank_references(scores: list[int]) -> list[int]:
    """Sort by descending score and break ties with the lower reference index."""
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=project_root / "data/gardens_point")
    parser.add_argument("--experiment", choices=(*EXPERIMENTS, "all"), default="E1",
                        help="Development experiment to run (default: E1)")
    parser.add_argument("--geometry", choices=("none", "affine", "homography", "both"),
                        default="none", help="RANSAC models to compare (default: none)")
    parser.add_argument("--nfeatures", type=int, default=500,
                        help="ORB feature budget per image (default: 500)")
    parser.add_argument("--ratio-geometry", action="store_true",
                        help="Apply the selected RANSAC models to ratio matches too")
    args = parser.parse_args()
    if args.nfeatures <= 0:
        parser.error("--nfeatures must be positive")
    if args.ratio_geometry and args.geometry == "none":
        parser.error("--ratio-geometry requires a RANSAC model via --geometry")

    dataset = GardensPointDataset(args.dataset_root)
    selected = tuple(EXPERIMENTS) if args.experiment == "all" else (args.experiment,)
    query_indices = DEVELOPMENT_QUERY_INDICES

    @cache
    def features(sequence: str, index: int):
        return extract_orb(dataset.load_image(sequence, index), nfeatures=args.nfeatures)

    geometry_options = {
        "none": (),
        "affine": ("affine",),
        "homography": ("homography",),
        "both": ("affine", "homography"),
    }
    models = geometry_options[args.geometry]
    ratio = 0.8
    matchers = (
        ("Mutual", match_orb, models),
        (f"Ratio ({ratio})", partial(match_orb_ratio, ratio=ratio),
         models if args.ratio_geometry else ()),
    )
    labels = [
        variant
        for label, _, matcher_models in matchers
        for variant in (label, *(f"{label} + {model}" for model in matcher_models))
    ]
    tolerance = 2
    print(f"OpenCV {cv2.__version__}, CPU, {cv2.getNumThreads()} OpenCV threads; "
          f"{args.nfeatures} ORB features; +/-{tolerance} ground truth", flush=True)
    print("Mean ms/query includes matching, any RANSAC verification, and ranking. "
          "Feature extraction and recall calculation are outside the timer.", flush=True)

    for experiment in selected:
        query_sequence, reference_sequence = EXPERIMENTS[experiment]
        reference_count = len(dataset.image_paths(reference_sequence))
        print(f"{experiment} development: {len(query_indices)} {query_sequence} queries, "
              f"{reference_count} {reference_sequence} references", flush=True)
        references = [features(reference_sequence, index) for index in range(reference_count)]
        rankings = {label: [] for label in labels}
        elapsed = dict.fromkeys(labels, 0.0)
        for count, query_index in enumerate(query_indices, 1):
            query_points, query_descriptors = features(query_sequence, query_index)
            for label, match, matcher_models in matchers:
                start = perf_counter()
                matches_by_reference = [
                    match(query_descriptors, reference_descriptors)
                    for _, reference_descriptors in references
                ]
                matching_seconds = perf_counter() - start

                start = perf_counter()
                rankings[label].append(rank_references([len(matches) for matches in matches_by_reference]))
                elapsed[label] += matching_seconds + (perf_counter() - start)

                for model in matcher_models:
                    variant = f"{label} + {model}"
                    start = perf_counter()
                    inlier_counts = [
                        int(geometric_inliers(query_points, reference_points, matches, model).sum())
                        for (reference_points, _), matches in zip(references, matches_by_reference)
                    ]
                    rankings[variant].append(rank_references(inlier_counts))
                    elapsed[variant] += matching_seconds + (perf_counter() - start)
            if models and count % 10 == 0:
                print(f"  {count}/{len(query_indices)} queries scored", flush=True)

        print(f"{'Method':<26} {'Recall@1':>9} {'Recall@5':>9} {'Recall@10':>9} {'ms/query':>10}", flush=True)
        for label, rows in rankings.items():
            recalls = [
                recall_at_k(rows, query_indices, k, reference_count=reference_count, tolerance=tolerance)
                for k in (1, 5, 10)
            ]
            columns = " ".join(f"{recall:>9.1%}" for recall in recalls)
            print(f"{label:<26} {columns} {elapsed[label] * 1000 / len(query_indices):>10.1f}", flush=True)
        print()
    print(f"Unique frames extracted: {features.cache_info().misses}", flush=True)


if __name__ == "__main__":
    main()
