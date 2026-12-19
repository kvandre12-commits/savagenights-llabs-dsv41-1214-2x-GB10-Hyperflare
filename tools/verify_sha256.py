#!/usr/bin/env python3
"""Streaming multi-threaded SHA-256 verifier for Hugging Face / local model snapshots.

- Streams files in 16 MiB chunks so memory usage stays flat (<128 MiB) even on 100 GiB Engram shards.
- Supports an optional verified-stamp JSON file recording (path, size, mtime_ns, sha256) so repeat runs
  skip re-reading unchanged files unless --force is passed.
- With --remove-bad, unlinks corrupted files (and their resolved HF blob if corrupt) so a subsequent
  `hf download` cleanly re-fetches only the broken shards.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path

CHUNK = 16 * 1024 * 1024


def parse_manifest(path: Path) -> list[tuple[str, str]]:
    entries = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed manifest line: {raw!r}")
        entries.append((parts[0].lower(), parts[1].strip()))
    return entries


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(CHUNK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_one(root: Path, expected: str, rel: str, cached: dict, force: bool) -> tuple[str, str, str]:
    p = root / rel
    if not p.is_file():
        return ("missing", rel, f"expected={expected}")
    st = p.stat()
    c = cached.get(rel)
    if (
        not force
        and c is not None
        and c.get("sha256") == expected
        and c.get("size") == st.st_size
        and c.get("mtime_ns") == st.st_mtime_ns
    ):
        return ("cached", rel, expected)
    actual = sha256_file(p)
    if actual != expected:
        return ("mismatch", rel, f"expected={expected} actual={actual}")
    return ("ok", rel, expected)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stamp", type=Path, default=None, help="JSON cache of verified (size, mtime_ns, sha256)")
    ap.add_argument("--force", action="store_true", help="Ignore stamp cache and re-hash every byte")
    ap.add_argument("--remove-bad", action="store_true", help="Remove corrupted files/blobs on mismatch")
    args = ap.parse_args()

    entries = parse_manifest(args.manifest)
    cached: dict = {}
    if args.stamp and args.stamp.is_file() and not args.force:
        try:
            cached = json.loads(args.stamp.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    if not args.dir.is_dir():
        print(f"[sha256] Directory does not exist yet: {args.dir} (0/{len(entries)} files)")
        return 1

    t0 = time.time()
    missing, mismatch = [], []
    hashed_cnt, cached_cnt = 0, 0
    new_cache = dict(cached)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(verify_one, args.dir, exp, rel, cached, args.force) for exp, rel in entries]
        for fut in concurrent.futures.as_completed(futs):
            status, rel, detail = fut.result()
            if status == "ok":
                hashed_cnt += 1
                st = (args.dir / rel).stat()
                new_cache[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": detail}
            elif status == "cached":
                cached_cnt += 1
            elif status == "missing":
                missing.append(rel)
            elif status == "mismatch":
                mismatch.append((rel, detail))
                new_cache.pop(rel, None)

    if args.stamp:
        args.stamp.parent.mkdir(parents=True, exist_ok=True)
        args.stamp.write_text(json.dumps(new_cache, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    dt = time.time() - t0
    if not missing and not mismatch:
        print(
            f"[sha256] VERIFIED {len(entries)}/{len(entries)} files in {args.dir} "
            f"(hashed={hashed_cnt}, stamp_hit={cached_cnt}, {dt:.1f}s)"
        )
        return 0

    if missing:
        print(f"[sha256] MISSING {len(missing)}/{len(entries)} files in {args.dir}:", file=sys.stderr)
        for rel in sorted(missing)[:10]:
            print(f"  - {rel}", file=sys.stderr)
        if len(missing) > 10:
            print(f"  ... (+{len(missing) - 10} more)", file=sys.stderr)
    if mismatch:
        print(f"[sha256] MISMATCH {len(mismatch)}/{len(entries)} files in {args.dir}:", file=sys.stderr)
        for rel, detail in sorted(mismatch):
            print(f"  - {rel}: {detail}", file=sys.stderr)
            if args.remove_bad:
                p = args.dir / rel
                try:
                    real = p.resolve()
                    if p.is_symlink():
                        p.unlink(missing_ok=True)
                    if real.is_file():
                        real.unlink(missing_ok=True)
                        print(f"    removed corrupt file: {real}", file=sys.stderr)
                except OSError as e:
                    print(f"    could not remove {p}: {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
