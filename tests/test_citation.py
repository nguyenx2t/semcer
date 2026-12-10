"""``semcer.cite()`` returns the paper's BibTeX, the same entry as the README."""

from __future__ import annotations

import re
from pathlib import Path

import semcer


def test_cite_returns_the_bibtex():
    bib = semcer.cite()
    assert bib == semcer.__citation__
    assert bib.startswith("@misc{nguyen2026semcer,")
    assert bib.rstrip().endswith("}")
    assert "author        = {Nguyen, Nguyen and Zang, Yongyi}" in bib
    assert "eprint        = {2610.20461}" in bib
    assert "url           = {https://arxiv.org/abs/2610.20461}" in bib
    assert "cite" in semcer.__all__


def test_cite_matches_the_readme():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    block = re.search(r"```bibtex\n(.*?)```", readme, re.S)
    assert block is not None
    assert block.group(1).strip() == semcer.cite().strip()
