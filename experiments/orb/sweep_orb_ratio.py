"""Compare ORB ratio thresholds on the Gardens Point development split."""

import argparse
from functools import cache
from pathlib import Path
from time import perf_counter

import cv2

from placelens_vpr.datasets import GardensPointDataset
from placelens_vpr.evaluation import EXPERIMENTS, rank_references
from placelens_vpr.metrics import recall_at_k
from placelens_vpr.methods.orb import extract_orb, filter_orb_ratio, nearest_orb_matches
from placelens_vpr.splits import DEVELOPMENT_QUERY_INDICES


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=project_root / "data/gardens_point")
    args = parser.parse_args()

    dataset = GardensPointDataset(args.dataset_root)
    query_ids = DEVELOPMENT_QUERY_INDICES
    reference_count = dataset.IMAGE_COUNT
    thresholds = (0.7, 0.8, 0.9)
    nfeatures = 1000
    tolerance = 2

    @cache
    def descriptors(sequence: str, index: int):
        return extract_orb(dataset.load_image(sequence, index), nfeatures=nfeatures)[1]

    print(f"OpenCV {cv2.__version__}, CPU, OpenCV threads: {cv2.getNumThreads()}", flush=True)
    print(f"{nfeatures} features; {len(query_ids)} development queries and "
          f"{reference_count} references per scenario; +/-{tolerance} ground truth", flush=True)
    print("Matching time = shared nearest-neighbor search + threshold filtering. "
          "Excludes extraction, ranking and metric calculation.", flush=True)
    print(f"{'Scenario':<9} {'Ratio':>5} {'R@1':>7} {'R@5':>7} {'R@10':>7} "
          f"{'Search s':>9} {'Filter s':>9} {'Match s':>9} {'ms/query':>9} {'Matches/pair':>12}", flush=True)

    for scenario, (query_sequence, reference_sequence) in EXPERIMENTS.items():
        references = [descriptors(reference_sequence, index) for index in range(reference_count)]
        queries = [descriptors(query_sequence, index) for index in query_ids]
        rankings = {ratio: [] for ratio in thresholds}
        filter_seconds = dict.fromkeys(thresholds, 0.0)
        match_counts = dict.fromkeys(thresholds, 0)
        search_seconds = 0.0
        for query in queries:
            start = perf_counter()
            neighbors = [nearest_orb_matches(query, reference) for reference in references]
            search_seconds += perf_counter() - start
            for ratio in thresholds:
                start = perf_counter()
                counts = [len(filter_orb_ratio(pair, ratio)) for pair in neighbors]
                filter_seconds[ratio] += perf_counter() - start
                match_counts[ratio] += sum(counts)
                rankings[ratio].append(rank_references(counts))
            del neighbors

        for ratio in thresholds:
            recalls = [
                recall_at_k(rankings[ratio], query_ids, k, reference_count=reference_count,
                            tolerance=tolerance)
                for k in (1, 5, 10)
            ]
            recall_columns = " ".join(f"{value:>7.1%}" for value in recalls)
            elapsed = search_seconds + filter_seconds[ratio]
            mean_matches = match_counts[ratio] / (len(query_ids) * reference_count)
            print(f"{scenario:<9} {ratio:>5.1f} {recall_columns} {search_seconds:>9.3f} "
                  f"{filter_seconds[ratio]:>9.3f} {elapsed:>9.3f} "
                  f"{elapsed * 1000 / len(query_ids):>9.1f} {mean_matches:>12.1f}", flush=True)
    print(f"Unique frames extracted: {descriptors.cache_info().misses}", flush=True)


if __name__ == "__main__":
    main()
