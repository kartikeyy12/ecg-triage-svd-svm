from ecg.datasets import AAMI_MAP, DS1, DS2, DROPPED_CLASSES, KEPT_CLASSES, PACED, split_of


def test_split_sizes_and_disjoint():
    assert len(DS1) == 22 and len(DS2) == 22 and len(PACED) == 4
    assert len(set(DS1)) == 22 and len(set(DS2)) == 22
    assert not (set(DS1) & set(DS2))
    assert not ((set(DS1) | set(DS2)) & set(PACED))
    assert len(set(DS1) | set(DS2) | set(PACED)) == 48


def test_split_of():
    assert split_of("101") == "DS1" and split_of("100") == "DS2"
    assert split_of("217") == "paced" and split_of("999") == "unlisted"


def test_aami_map_classes():
    assert set(AAMI_MAP.values()) == set(KEPT_CLASSES) | set(DROPPED_CLASSES)
    assert {k for k, v in AAMI_MAP.items() if v == "N"} == set("NLRej")
    assert {k for k, v in AAMI_MAP.items() if v == "S"} == set("AaJS")
    assert {k for k, v in AAMI_MAP.items() if v == "V"} == set("VE")
