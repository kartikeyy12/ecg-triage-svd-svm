"""Record lists and AAMI beat-class mapping (single source of truth).

DS1/DS2: inter-patient split of de Chazal et al., as given in the project spec.
Paced records are excluded. AAMI mapping: N/S/V as in the spec; F = {F};
Q = {/, f, Q} (the usual AAMI EC57 grouping of paced/unclassifiable beats).
F and Q are dropped from training and evaluation.
"""
from __future__ import annotations

DS1: tuple[str, ...] = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
)
DS2: tuple[str, ...] = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
)
PACED: tuple[str, ...] = ("102", "104", "107", "217")

AAMI_MAP: dict[str, str] = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
KEPT_CLASSES: tuple[str, ...] = ("N", "S", "V")
DROPPED_CLASSES: tuple[str, ...] = ("F", "Q")
ALL_AAMI: tuple[str, ...] = KEPT_CLASSES + DROPPED_CLASSES


def split_of(record: str) -> str:
    """Return 'DS1', 'DS2', 'paced' or 'unlisted' for an MIT-BIH record name."""
    if record in DS1:
        return "DS1"
    if record in DS2:
        return "DS2"
    if record in PACED:
        return "paced"
    return "unlisted"
