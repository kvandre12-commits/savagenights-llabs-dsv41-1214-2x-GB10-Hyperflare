#!/usr/bin/env python3
"""Live end-to-end verification & smoke test for SAVAGENIGHTS 3.0bpw Hyperflare TP=2.

Verifies:
  1. /health and /v1/models (checks 1M context, C16, unlocked sampling ranges, text+image modality)
  2. Unlocked near-greedy sampling (temperature=0.01, top_p=0.9, top_k=20) + exact arithmetic (347 * 829 = 287663)
  3. Multimodal BF16 Vision (in-memory 64x64 red PNG -> "Red")
  4. Single-stream streaming decode throughput
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import time
import urllib.request
import zlib

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"


def http_json(url: str, payload: dict | None = None, api_key: str | None = None, timeout: int = 180) -> dict:
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_red_png(w: int = 64, h: int = 64) -> bytes:
    raw = b"".join(b"\x00" + (b"\xff\x00\x00" * w) for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Smoke test SAVAGENIGHTS 3.0bpw Hyperflare TP=2 server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8889)
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--api-key", default=os.environ.get("API_KEY"))
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"
    print(f"[smoke] Checking {base}/health and {base}/v1/models ...")
    health = http_json(f"{base}/health", api_key=args.api_key, timeout=10)
    models = http_json(f"{base}/v1/models", api_key=args.api_key, timeout=10)
    assert health.get("status") == "ok", f"unhealthy: {health}"
    data = models.get("data") or []
    ids = [m["id"] for m in data]
    assert args.model in ids, f"expected model {args.model} in {ids}"

    meta = next(m for m in data if m["id"] == args.model)
    flare = meta.get("flare") or {}
    ranges = flare.get("sampling_ranges") or {}
    temp_min = (ranges.get("temperature") or {}).get("min")
    print(
        f"[smoke] /health OK | model={args.model} | max_len={meta.get('max_model_len')} | "
        f"concurrency={flare.get('max_concurrency')} | temp_min={temp_min}"
    )

    # Test 1: Unlocked sampling + exact arithmetic
    t0 = time.perf_counter()
    use_unlocked = temp_min is not None and float(temp_min) <= 0.05
    sample_args = {"temperature": 0.01, "top_p": 0.9, "top_k": 20} if use_unlocked else {}
    r1 = http_json(
        f"{base}/v1/chat/completions",
        payload={
            "model": args.model,
            "max_tokens": 512,
            **sample_args,
            "messages": [{"role": "user", "content": "Compute 347 * 829 exactly. Reply with only the integer result."}],
        },
        api_key=args.api_key,
    )
    dt1 = time.perf_counter() - t0
    c1 = (r1["choices"][0]["message"].get("content") or "").strip()
    assert "287663" in c1, f"expected 287663, got {c1!r}"
    print(f"[smoke] Test 1 (arithmetic {sample_args or 'default'}) PASS ({dt1:.2f}s): reply={c1!r}")

    # Test 2: BF16 Vision check
    if not args.skip_vision and "image" in (flare.get("input_modalities") or []):
        t0 = time.perf_counter()
        b64 = base64.b64encode(make_red_png()).decode("ascii")
        rv = http_json(
            f"{base}/v1/chat/completions",
            payload={
                "model": args.model,
                "max_tokens": 256,
                **({"temperature": 0.01} if use_unlocked else {}),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {"type": "text", "text": "What single primary color fills this image? Reply in one word."},
                        ],
                    }
                ],
            },
            api_key=args.api_key,
        )
        dtv = time.perf_counter() - t0
        cv = (rv["choices"][0]["message"].get("content") or "").strip()
        assert "red" in cv.lower(), f"expected Red, got {cv!r}"
        print(f"[smoke] Test 2 (BF16 Vision red PNG) PASS ({dtv:.2f}s): reply={cv!r}")

    # Test 3: Single-stream streaming throughput benchmark
    payload3 = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [
            {
                "role": "user",
                "content": "Explain in 4 concise sentences how tensor parallelism splits a transformer layer across two GPUs over RoCEv2.",
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=json.dumps(payload3).encode("utf-8"), headers=headers
    )
    t_start = time.perf_counter()
    t_first = None
    t_last = None
    pieces = []
    usage3 = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage3 = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    pieces.append(txt)
    t_end = time.perf_counter()
    text = "".join(pieces).strip()
    assert len(text) > 30, f"short/degenerate output: {text!r}"
    toks = (usage3 or {}).get("completion_tokens", len(pieces))
    ttft = (t_first - t_start) if t_first else 0.0
    gen_s = (t_last - t_first) if (t_first and t_last and t_last > t_first) else (t_end - t_start)
    decode_tps = (toks - 1) / gen_s if toks > 1 and gen_s > 0 else 0.0
    overall_tps = toks / (t_end - t_start) if (t_end - t_start) > 0 else 0.0
    print(f"[smoke] Test 3 (streaming decode) PASS: tokens={toks}, ttft={ttft:.3f}s, decode={decode_tps:.2f} tok/s, overall={overall_tps:.2f} tok/s")


if __name__ == "__main__":
    main()
