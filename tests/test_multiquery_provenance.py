"""Keep the measured single-query implementation and its evidence immutable."""

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "validation/multiquery_upstream.json").read_text())


@pytest.mark.parametrize("relative,digest", MANIFEST["preserved_files"].items())
def test_original_single_query_files_are_unchanged(relative, digest, v210_runtime):
    path = (v210_runtime / Path(relative).relative_to("src/attnres")
            if relative.startswith("src/attnres/") else ROOT / relative)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_historical_frozen_contract_does_not_certify_new_exports():
    """A changed candidate must not inherit the old artifact's qualification."""
    frozen = json.loads((ROOT / "validation/frozen-2.0.1.json").read_text())
    assert frozen["src/attnres/__init__.py"] != hashlib.sha256(
        (ROOT / "src/attnres/__init__.py").read_bytes()).hexdigest()
    from benchmarks.run import assert_frozen_hashes
    assert_frozen_hashes(ROOT)



def test_starting_main_is_exactly_pinned():
    assert MANIFEST["starting_main_sha"] == "658dc1bd5e1d3ad6db0da1d415b9871aaf2374f6"
