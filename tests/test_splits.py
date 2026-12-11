"""The shipped slide lists match the paper's split (supplementary Table S1)."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import pytest

SPLITS = Path(__file__).resolve().parents[1] / "splits"

# slides (case groups) per source: training (all 342), validation, familiar, unseen
TABLE_S1 = {
    "ACROBAT": [(143, 72), (28, 14), (28, 14), None],
    "TCGA": [(106, 103), (32, 32), (32, 32), None],
    "MONKEY": [(41, 27), (6, 6), (8, 6), None],
    "DLBCL-Morphology": [(30, 5), (6, 1), (6, 1), None],
    "MSKCC": [(22, 22), (5, 5), (5, 5), None],
    "Most Wiedzy": [None, None, None, (32, 32)],
    "NADT-Prostate": [None, None, None, (21, 2)],
    "HISTAI": [None, None, None, (3, 3)],
    "Human Protein Atlas": [None, None, None, (1, 1)],
}
COLUMN = {
    "train": 0,
    "train_excluded": 0,
    "val": 1,
    "test_familiar": 2,
    "test_unseen": 3,
}


@pytest.fixture(scope="module")
def rows():
    with (SPLITS / "twi_split.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def _ids(name: str) -> list[str]:
    return (SPLITS / name).read_text().splitlines()


def test_every_slide_once_with_every_field(rows):
    assert len(rows) == 555 and len({r["slide_id"] for r in rows}) == 555
    assert list(rows[0]) == ["slide_id", "source", "stain", "split", "case_group"]
    assert all(all(r.values()) for r in rows)
    assert len({r["source"] for r in rows}) == 9
    assert len({r["stain"] for r in rows}) == 35
    assert Counter(r["split"] for r in rows) == {
        "train": 339,
        "train_excluded": 3,
        "val": 77,
        "test_familiar": 79,
        "test_unseen": 57,
    }


def test_slides_and_case_groups_per_source_match_table_s1(rows):
    slides = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(set))
    for r in rows:
        column = COLUMN[r["split"]]
        slides[r["source"]][column] += 1
        groups[r["source"]][column].add(r["case_group"])
    assert set(slides) == set(TABLE_S1)
    for source, cells in TABLE_S1.items():
        for column, cell in enumerate(cells):
            got = (slides[source][column], len(groups[source][column]))
            assert got == (cell or (0, 0)), (source, column)


def test_splits_are_case_disjoint_and_test_has_96_case_groups(rows):
    part = {}
    for r in rows:
        split = "train" if r["split"].startswith("train") else r["split"]
        assert part.setdefault(r["case_group"], split) == split, r
    test = [r for r in rows if r["split"].startswith("test")]
    per_group = Counter(r["case_group"] for r in test)
    familiar = {r["case_group"] for r in test if r["split"] == "test_familiar"}
    unseen = {r["case_group"] for r in test if r["split"] == "test_unseen"}
    assert (len(per_group), len(familiar), len(unseen)) == (96, 58, 38)
    assert max(per_group.values()) == 18
    nadt = Counter(r["case_group"] for r in rows if r["source"] == "NADT-Prostate")
    assert nadt == {"nadt_1001": 18, "nadt_1026": 3}


def test_plain_lists_match_the_table(rows):
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r["slide_id"])
    train = _ids("train.txt")
    assert train == sorted(by_split["train"])  # the paper code's order
    for name in ("val", "test_familiar", "test_unseen"):
        assert _ids(f"{name}.txt") == sorted(by_split[name])
    # global WHOLE2A anchors: every 17th (seed 5122026) or 16th training slide
    assert _ids("anchors_seed5122026.txt") == train[::17]
    assert _ids("anchors_seed20261207_20261208.txt") == train[::16]
    assert (len(train[::17]), len(train[::16])) == (20, 22)
    assert len(_ids("hyreco_bleed.txt")) == 4
