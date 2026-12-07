"""BEIR dataset builder — turns `Concept`s (+ alphabetic-index pairs) into a BEIR folder."""

from .builder import LOOKUP, SPLITS, SYNONYM, BuildStats, build_dataset, format_stats

__all__ = ["LOOKUP", "SPLITS", "SYNONYM", "BuildStats", "build_dataset", "format_stats"]
