#!/usr/bin/env python3
"""Stage a unified zero-copy Hyperflare/Ignition source checkpoint for DeepSeek-V4.1-Flash-1214.

Combines:
  - Shards 01..46 from the converted 3.0bpw EXL3 + 4-bit MTP directory (all 40 backbone layers at 3.0bpw,
    dense MLA/shared experts at 5.0bpw, indexers/lm_head at 6.0bpw, 4-bit EXL3 mtp.{0,1,2}, BF16 vision)
  - Unquantized FP8 Engram shards 47..48 (188.8 GiB) from deepseek-ai/DeepSeek-V4.1-Flash-1214

Creates symlinks (zero extra disk duplication) plus a merged model.safetensors.index.json containing
all 192,495 tensors across 48 shards (~422.05 GB total).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import sys


def read_safetensors_header(path: pathlib.Path) -> tuple[dict, int]:
    with open(path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hlen))
    total_bytes = 0
    keys = []
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        keys.append(k)
        start, end = meta["data_offsets"]
        total_bytes += end - start
    return keys, total_bytes


def link_force(src: pathlib.Path, dst: pathlib.Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage zero-copy unified 48-shard DeepSeek-V4.1-Flash-1214 checkpoint for Ignition")
    ap.add_argument("--converted", required=True, help="Directory containing converted 3.0bpw + 4-bit MTP shards (00001..00046)")
    ap.add_argument("--engram", required=True, help="Directory containing base FP8 Engram shards 47-48")
    ap.add_argument("--out", required=True, help="Output staging directory (e.g. ./flare-src)")
    args = ap.parse_args()

    conv = pathlib.Path(args.converted).resolve()
    eng = pathlib.Path(args.engram).resolve()
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    conv_idx_path = conv / "model.safetensors.index.json"
    if not conv_idx_path.is_file():
        print(f"ERROR: missing {conv_idx_path}", file=sys.stderr)
        return 1

    # Symlink metadata, tokenizer, config, chat template, vision encoding assets
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "encoding",
        "LICENSE",
    ):
        p = conv / name
        if not p.exists():
            p = eng / name
        if p.exists():
            link_force(p, out / name)

    # Load converted index and keep all tensors from shards 01..46 (drop empty/dummy shard 47 if present)
    conv_idx = json.loads(conv_idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = {}
    shards_seen: set[str] = set()
    total_size = 0

    for shard_name in sorted(set(conv_idx["weight_map"].values())):
        if "00047-of-00047" in shard_name:
            continue
        src_shard = conv / shard_name
        if not src_shard.is_file():
            print(f"ERROR: missing converted shard {src_shard}", file=sys.stderr)
            return 1
        link_force(src_shard, out / shard_name)
        keys, nbytes = read_safetensors_header(src_shard)
        total_size += nbytes
        shards_seen.add(shard_name)
        for k in keys:
            weight_map[k] = shard_name

    # Add unquantized FP8 Engram shards 47-48 from base checkpoint
    for shard_name in (
        "model-00047-of-00048.safetensors",
        "model-00048-of-00048.safetensors",
    ):
        src_shard = eng / shard_name
        if not src_shard.is_file():
            print(f"ERROR: missing Engram shard {src_shard}", file=sys.stderr)
            return 1
        link_force(src_shard, out / shard_name)
        keys, nbytes = read_safetensors_header(src_shard)
        total_size += nbytes
        shards_seen.add(shard_name)
        for k in keys:
            weight_map[k] = shard_name

    merged = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps(merged, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[stage] Staged {len(shards_seen)} shards ({len(weight_map):,} tensors, "
        f"{total_size / 1e9:.2f} GB) in {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
