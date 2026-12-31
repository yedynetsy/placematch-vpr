"""Evaluate the frozen ORB baseline on the held-out Gardens Point queries."""

import argparse
from functools import cache
from pathlib import Path
from time import perf_counter

import cv2

from placelens_vpr.datasets import GardensPointDataset
from placelens_vpr.evaluation import EXPERIMENTS, rank_references
from placelens_vpr.metrics import recall_at_k
from placelens_vpr.methods.orb import extract_orb, match_orb_ratio
from placelens_vpr.splits import FINAL_QUERY_INDICES


NFEATURES = 1000
RATIO_THRESHOLD = 0.8
GROUND_TRUTH_TOLERANCE = 2


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=project_root / "data/gardens_point")
    args = parser.parse_args()
    dataset = GardensPointDataset(args.dataset_root)
    query_ids = FINAL_QUERY_INDICES

    @cache
    def extract(sequence: str, index: int):
        image = dataset.load_image(sequence, index)
        start = perf_counter()
        _, descriptors = extract_orb(image, nfeatures=NFEATURES)
        return descriptors, perf_counter() - start

    print(f"Frozen ORB: {NFEATURES} features, Hamming ratio {RATIO_THRESHOLD}, no RANSAC; "
          f"+/-{GROUND_TRUTH_TOLERANCE} ground truth", flush=True)
    print(f"OpenCV {cv2.__version__}, CPU, {cv2.getNumThreads()} OpenCV threads", flush=True)
    print("Extraction includes grayscale conversion and ORB. Retrieval includes matching and "
          "ranking with cached descriptors. Timings exclude image loading and recall scoring.", flush=True)
    print("Overlapping frames reuse their descriptors and recorded extraction times. "
          "Reference storage is the raw descriptor arrays only.", flush=True)

    for scenario, (query_sequence, reference_sequence) in EXPERIMENTS.items():
        reference_count = len(dataset.image_paths(reference_sequence))
        print(f"\n{scenario}: {len(query_ids)} held-out {query_sequence} queries, "
              f"{reference_count} {reference_sequence} references", flush=True)
        references = [extract(reference_sequence, index) for index in range(reference_count)]
        queries = [extract(query_sequence, index) for index in query_ids]
        reference_seconds = sum(seconds for _, seconds in references)
        query_seconds = sum(seconds for _, seconds in queries)
        storage_bytes = sum(descriptors.nbytes for descriptors, _ in references)

        start = perf_counter()
        rankings = [
            rank_references([
                len(match_orb_ratio(query, reference, ratio=RATIO_THRESHOLD))
                for reference, _ in references
            ])
            for query, _ in queries
        ]
        retrieval_seconds = perf_counter() - start
        recalls = [
            recall_at_k(rankings, query_ids, k, reference_count=reference_count,
                        tolerance=GROUND_TRUTH_TOLERANCE)
            for k in (1, 5, 10)
        ]
        print(" | ".join(f"Recall@{k}: {value:.2%} ({round(value * len(query_ids))}/{len(query_ids)})"
                         for k, value in zip((1, 5, 10), recalls)), flush=True)
        print(f"Reference extraction: {reference_seconds:.3f} s", flush=True)
        print(f"Query extraction: {query_seconds:.3f} s total, "
              f"{query_seconds * 1000 / len(query_ids):.2f} ms/query", flush=True)
        print(f"Retrieval: {retrieval_seconds:.3f} s total, "
              f"{retrieval_seconds * 1000 / len(query_ids):.2f} ms/query", flush=True)
        print(f"Reference descriptor storage: {storage_bytes} bytes "
              f"({storage_bytes / 1024**2:.3f} MiB)", flush=True)
    print(f"\nUnique frames extracted: {extract.cache_info().misses}", flush=True)


if __name__ == "__main__":
    main()
