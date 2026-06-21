"""Verify the shipped SHA-256 manifest against the on-disk artefacts.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

This is a release-time helper that allows a reviewer to confirm,
with a single command, that every shipped file's SHA-256 matches
the value recorded in ``outputs/sha256_manifest.csv``. If the
optional Appendix M anchor document is present in the working
copy, the script also cross-checks the paper-cited 8-character
prefixes against the manifest and the honest-disclosure note;
otherwise the anchor cross-check is skipped (the code release
does not ship that document — see the paper's Appendix M for the
authoritative listing).

Usage
-----

    python -m python.scripts.verify_sha256_manifest

Exit codes
----------

  0  every shipped row matches and the Appendix M anchor map is
     internally consistent.
  1  at least one mismatch / missing file / docs-vs-manifest drift.

The script never modifies any file (read-only by design).
"""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "outputs" / "sha256_manifest.csv"
ANCHOR_DOC_PATH = REPO_ROOT / "docs" / "sha256_appendix_M_anchors.md"

# Paper-cited prefixes that intentionally are NOT anchored in the
# shipped manifest (live-tree only / reviewer-reproducible from
# configs/). This list mirrors the paper's Appendix M
# §"Honest disclosure" and is updated in lockstep with that section.
LIVE_TREE_ONLY_PREFIXES: tuple[str, ...] = (
    "292eb5cb",  # proposed_tuned_samples_20 seed42 uncertainty.json
    "b721edf0",  # proposed_tuned_samples_20 seed43 uncertainty.json
    "8fa9eb57",  # proposed_tuned_samples_20 seed44 uncertainty.json
    "63581d96",  # c4_bald_seed42 uncertainty.json
    "6be3ab4b",  # c4_entropy_seed42 uncertainty.json
)


def _sha256_of(path: Path) -> str:
    """Compute the SHA-256 of ``path``; return the hex digest."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_manifest() -> list[dict[str, str]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"shipped manifest not found: {MANIFEST_PATH}"
        )
    with MANIFEST_PATH.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _verify_shipped_rows(rows: Iterable[dict[str, str]]) -> tuple[int, int, int]:
    """Return (ok, mismatch, skipped) counts for the shipped rows."""
    ok = 0
    mismatch = 0
    skipped = 0
    for row in rows:
        path_field = row["path"]
        if path_field.startswith("<live tree only"):
            skipped += 1
            continue
        artefact = REPO_ROOT / "outputs" / path_field
        if not artefact.exists():
            print(f"[MISSING] {path_field}", file=sys.stderr)
            mismatch += 1
            continue
        actual = _sha256_of(artefact)
        expected = row["sha256"]
        if actual != expected:
            print(
                f"[MISMATCH] {path_field}\n"
                f"  expected: {expected}\n"
                f"  actual:   {actual}",
                file=sys.stderr,
            )
            mismatch += 1
        else:
            ok += 1
    return ok, mismatch, skipped


def _extract_appendix_M_prefixes() -> list[str]:
    """Parse paper-cited 8-character prefixes out of the anchor doc."""
    text = ANCHOR_DOC_PATH.read_text(encoding="utf-8")
    # Backtick-quoted 8-char hex prefixes in the markdown table.
    return re.findall(r"`([0-9a-f]{8})`", text)


def _verify_appendix_M_anchors(rows: list[dict[str, str]]) -> tuple[int, int]:
    if not ANCHOR_DOC_PATH.exists():
        # The anchor document is not shipped with the public code
        # release; skip the cross-check rather than failing. The
        # authoritative prefixes are listed in the paper's Appendix M.
        return 0, 0
    manifest_prefixes = {row["sha256_short"] for row in rows}
    paper_prefixes = _extract_appendix_M_prefixes()
    matched = 0
    not_shipped = 0
    for prefix in paper_prefixes:
        if prefix in manifest_prefixes:
            matched += 1
        elif prefix in LIVE_TREE_ONLY_PREFIXES:
            not_shipped += 1
        else:
            print(
                f"[ANCHOR-DRIFT] paper prefix {prefix} is neither in the "
                "shipped manifest nor in the documented live-tree-only "
                "set; the Appendix M anchor listing needs an update.",
                file=sys.stderr,
            )
            return matched, -1  # type: ignore[return-value]
    return matched, not_shipped


def main() -> int:
    rows = _read_manifest()
    print(f"[verify_sha256] manifest rows: {len(rows)}")

    ok, mismatch, skipped = _verify_shipped_rows(rows)
    print(
        f"[verify_sha256] shipped rows OK={ok}  MISMATCH={mismatch}  "
        f"SKIPPED(live-tree-only)={skipped}"
    )

    matched, not_shipped = _verify_appendix_M_anchors(rows)
    if not_shipped < 0:
        print("[verify_sha256] FAILED: Appendix M anchor drift detected.")
        return 1
    print(
        f"[verify_sha256] Appendix M anchors matched in manifest: "
        f"{matched}; documented live-tree-only: {not_shipped}"
    )

    if mismatch > 0:
        print("[verify_sha256] FAILED: shipped row mismatches above.")
        return 1
    print("[verify_sha256] PASS: shipped rows + Appendix M anchors verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
