"""Compare three ORB feature budgets on the Gardens Point development split."""

import argparse
from functools import cache, partial
from pathlib import Path
from time import perf_counter

import cv2

from placelens_vpr.datasets import GardensPointDataset
from placelens_vpr.evaluation import EXPERIMENTS, rank_references
from placelens_vpr.metrics import recall_at_k
from placelens_vpr.methods.orb import extract_orb, match_orb, match_orb_ratio
from placelens_vpr.splits import DEVELOPMENT_QUERY_INDICES


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=project_root / "data/gardens_point")
    args = parser.parse_args()

    dataset = GardensPointDataset(args.dataset_root)
    query_ids = DEVELOPMENT_QUERY_INDICES
    reference_count = dataset.IMAGE_COUNT
    tolerance = 2
    methods = (("Mutual", match_orb), ("Ratio (0.8)", partial(match_orb_ratio, ratio=0.8)))
    reference_sequences = sorted({reference for _, reference in EXPERIMENTS.values()})
    query_sequences = sorted({query for query, _ in EXPERIMENTS.values()})
    print(f"OpenCV {cv2.__version__}, CPU, OpenCV threads: {cv2.getNumThreads()}", flush=True)
    print(f"{len(query_ids)} development queries and {reference_count} references per scenario, "
          f"+/-{tolerance} ground truth", flush=True)
    print("Extraction includes image loading and ORB. Retrieval uses cached descriptors and "
          "includes matching and ranking only. Timings are single-run wall clock.", flush=True)

    for nfeatures in (500, 1000, 2000):
        @cache
        def descriptors(sequence: str, index: int):
            return extract_orb(dataset.load_image(sequence, index), nfeatures=nfeatures)[1]

        start = perf_counter()
        references = {
            sequence: [descriptors(sequence, index) for index in range(reference_count)]
            for sequence in reference_sequences
        }
        reference_seconds = perf_counter() - start
        start = perf_counter()
        queries = {
            sequence: [descriptors(sequence, index) for index in query_ids]
            for sequence in query_sequences
        }
        query_seconds = perf_counter() - start
        unique_frames = descriptors.cache_info().misses
        print(f"\nnfeatures={nfeatures}: {unique_frames} unique frames; "
              f"reference build={reference_seconds:.3f} s, "
              f"additional query build={query_seconds:.3f} s", flush=True)
        print(f"{'Scenario':<9} {'Method':<12} {'R@1':>7} {'R@5':>7} {'R@10':>7} "
              f"{'Retrieval s':>12} {'ms/query':>10}", flush=True)

        for scenario, (query_sequence, reference_sequence) in EXPERIMENTS.items():
            for label, match in methods:
                start = perf_counter()
                rankings = [
                    rank_references([len(match(query, reference))
                                     for reference in references[reference_sequence]])
                    for query in queries[query_sequence]
                ]
                elapsed = perf_counter() - start
                recalls = [
                    recall_at_k(rankings, query_ids, k, reference_count=reference_count,
                                tolerance=tolerance)
                    for k in (1, 5, 10)
                ]
                recall_columns = " ".join(f"{value:>7.1%}" for value in recalls)
                print(f"{scenario:<9} {label:<12} {recall_columns} {elapsed:>12.3f} "
                      f"{elapsed * 1000 / len(query_ids):>10.1f}", flush=True)
        descriptors.cache_clear()


if __name__ == "__main__":
    main()
