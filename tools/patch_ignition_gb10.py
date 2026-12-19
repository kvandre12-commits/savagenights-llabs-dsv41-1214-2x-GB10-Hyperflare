#!/usr/bin/env python3
"""Apply GB10 121 GiB UMA preparation patches cleanly & idempotently to Ignition.

Why these two patches are needed on 2x NVIDIA DGX Spark (121.6 GiB UMA) when compiling
an all-40-layer 3.0bpw EXL3 DeepSeek-V4.1-Flash-1214 checkpoint (106.89 GiB/rank resident):
  1. ignition/preparation/host_memory.py:
     - Upstream _HEADROOM_BYTES = 8 GiB clamps the kernel tuning scratch limit to 0 B
       when ~3 GiB remains after loading 106.89 GiB weights (NVIDIA/hyperflare-inference#270).
     - Lower _HEADROOM_BYTES to 512 MiB and _WORKER_BYTES to 768 MiB, and cap post-scratch
       tuning_limits() headroom to 512 MiB while keeping aggressive GC below 8 GiB.
  2. ignition/preparation/compile_pool.py:
     - On unified-memory integrated GPUs (GB10), a spawned CompilePool child worker can fail
       cuDevicePrimaryCtxRetain with CUDA_ERROR_OUT_OF_MEMORY when free UMA is ~4-6 GiB.
     - Probe CUDA context creation once in the child worker; if it OOMs, automatically fall
       back to compiling in-process inside a throwaway torch.cuda.MemPool() and release it
       after each forward.
"""
from __future__ import annotations

import argparse
import pathlib
import py_compile
import sys


def patch_host_memory(path: pathlib.Path) -> bool:
    src = path.read_text(encoding="utf-8")
    orig = src

    replacements = [
        ("_WORKER_BYTES = 4 << 30", "_WORKER_BYTES = 768 << 20"),
        ("_WORKER_BYTES = 2 << 30", "_WORKER_BYTES = 768 << 20"),
        ("_WORKER_BYTES = 1 << 30", "_WORKER_BYTES = 768 << 20"),
        ("_HEADROOM_BYTES = 8 << 30", "_HEADROOM_BYTES = 512 << 20"),
        ("_HEADROOM_BYTES = 4 << 30", "_HEADROOM_BYTES = 512 << 20"),
        ("_HEADROOM_BYTES = 2 << 30", "_HEADROOM_BYTES = 512 << 20"),
        (
            "    headroom = max(os_headroom, headroom_bytes)",
            "    headroom = min(max(os_headroom, headroom_bytes), 512 << 20)",
        ),
    ]
    for old, new in replacements:
        if old in src:
            src = src.replace(old, new)

    assert "_HEADROOM_BYTES = 512 << 20" in src, f"Expected _HEADROOM_BYTES=512MiB in {path}"
    assert "_WORKER_BYTES = 768 << 20" in src, f"Expected _WORKER_BYTES=768MiB in {path}"
    assert "min(max(os_headroom, headroom_bytes), 512 << 20)" in src, f"Expected capped tuning headroom in {path}"

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        print(f"[patch_ignition] Patched {path}")
        return True
    print(f"[patch_ignition] Already patched: {path}")
    return False


def patch_compile_pool(path: pathlib.Path) -> bool:
    src = path.read_text(encoding="utf-8")
    orig = src

    if "_probe_cuda_context" not in src:
        anchor_fn = "def _compile_forward("
        assert anchor_fn in src, f"Could not find {anchor_fn!r} in {path}"
        probe_block = (
            "@_defer_full_collection()\n"
            "def _probe_cuda_context(device):\n"
            "    torch.cuda.set_device(device)\n"
            "    return True\n\n\n"
        )
        src = src.replace(anchor_fn, probe_block + anchor_fn, 1)

    if "self._in_process = False" not in src:
        init_anchor = "        self.pool = None\n"
        assert init_anchor in src, f"Could not find self.pool = None in {path}"
        src = src.replace(init_anchor, init_anchor + "        self._in_process = False\n", 1)

    if "if not self._in_process and self.pool is None:" not in src:
        old_submit = (
            "        if self.pool is None:\n"
            "            runtime_patches.apply()\n"
            "            if os.name == \"nt\":\n"
            "                self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context(\"spawn\"))\n"
            "            else:\n"
            "                self.pool = SubprocPool(self.workers, kind=SubprocKind.SPAWN)\n"
            "        return self.pool.submit(_compile_forward, payload, self.device, self.options, str(path),\n"
            "                                torch.get_num_threads(), torch.is_grad_enabled(), extra_roots)"
        )
        new_submit = (
            "        if not self._in_process and self.pool is None:\n"
            "            runtime_patches.apply()\n"
            "            if os.name == \"nt\":\n"
            "                self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context(\"spawn\"))\n"
            "            else:\n"
            "                self.pool = SubprocPool(self.workers, kind=SubprocKind.SPAWN)\n"
            "            if torch.cuda.get_device_properties(self.device).is_integrated:\n"
            "                try:\n"
            "                    self.pool.submit(_probe_cuda_context, self.device).result()\n"
            "                except Exception as exc:\n"
            "                    if \"out of memory\" in str(exc).lower() or \"cuDevicePrimaryCtxRetain\" in str(exc):\n"
            "                        try:\n"
            "                            self.pool.shutdown()\n"
            "                        except Exception:\n"
            "                            pass\n"
            "                        self.pool = None\n"
            "                        self._in_process = True\n"
            "                    else:\n"
            "                        raise\n"
            "        if self._in_process:\n"
            "            from concurrent.futures import Future\n"
            "            fut = Future()\n"
            "            try:\n"
            "                tmp_pool = torch.cuda.MemPool()\n"
            "                with torch.cuda.use_mem_pool(tmp_pool, device=self.device):\n"
            "                    _compile_forward(payload, self.device, self.options, str(path),\n"
            "                                     torch.get_num_threads(), torch.is_grad_enabled(), extra_roots)\n"
            "                del tmp_pool\n"
            "                torch._dynamo.reset()\n"
            "                host_memory.release_unused()\n"
            "                torch.cuda.empty_cache()\n"
            "                fut.set_result(None)\n"
            "            except BaseException as exc:\n"
            "                fut.set_exception(exc)\n"
            "            return fut\n"
            "        return self.pool.submit(_compile_forward, payload, self.device, self.options, str(path),\n"
            "                                torch.get_num_threads(), torch.is_grad_enabled(), extra_roots)"
        )
        assert old_submit in src, f"Could not locate submit_payload block in {path}"
        src = src.replace(old_submit, new_submit, 1)

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        print(f"[patch_ignition] Patched {path}")
        return True
    print(f"[patch_ignition] Already patched: {path}")
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch Ignition for 2x DGX Spark GB10 121 GiB UMA 3.0bpw compilation")
    ap.add_argument("--venv", required=True, help="Path to hyperflare-recipes .venv directory")
    args = ap.parse_args()

    venv = pathlib.Path(args.venv)
    matches = list(venv.glob("lib/python*/site-packages/ignition/preparation"))
    if not matches:
        print(f"ERROR: could not find ignition/preparation under {venv}", file=sys.stderr)
        return 1
    prep_dir = matches[0]
    patch_host_memory(prep_dir / "host_memory.py")
    patch_compile_pool(prep_dir / "compile_pool.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
