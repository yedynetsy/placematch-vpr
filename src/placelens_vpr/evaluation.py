"""Shared Gardens Point scenarios and reference ranking."""

# Each pair is (query sequence, reference sequence).
EXPERIMENTS = {
    "E1": ("day_left", "day_right"),
    "E2": ("night_right", "day_right"),
    "E3": ("night_right", "day_left"),
}


def rank_references(scores: list[int]) -> list[int]:
    """Sort by descending score and break ties with the lower reference index."""
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))
