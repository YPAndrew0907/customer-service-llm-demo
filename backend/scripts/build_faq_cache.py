"""Build the FAQ bank's phrasing-vector cache ahead of time, so the server starts without encoding.

Usage: build_faq_cache.py [--bank PATH]   (default: data/references.json, or LLMDEMO_REFERENCES)

The cache is <bank folder>/.cache/<stem>-<sha1>.npy (a float32 matrix, one row of mean static word rows per phrasing,
in file order) with the ids and phrasings in <stem>-<sha1>.json. The sha1 covers the bank file and the encoder, so the
server (llmdemo.trace.ReferenceBank) uses a cache only when the file is unchanged and encodes again otherwise. Run it
after every merge (backend/scripts/merge_faq.py --write builds it too, through its line check)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmdemo.encoder import get_encoder  # noqa: E402
from llmdemo.trace import REFERENCES_PATH, ReferenceBank  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, default=REFERENCES_PATH)
    a = ap.parse_args()
    enc = get_encoder()
    t0 = time.perf_counter()
    bank = ReferenceBank(enc, a.bank)
    elapsed = time.perf_counter() - t0
    npy, ids = bank.cache_files()
    print(f"{a.bank}: {len(bank.items)} phrasings, {len({it['group'] for it in bank.items})} topics; "
          f"ready in {elapsed:.1f} s; cache {npy} ({npy.stat().st_size / 1e6:.1f} MB) and {ids.name} "
          f"({ids.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
