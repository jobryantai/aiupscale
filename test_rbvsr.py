#!/usr/bin/env python3
"""
test_rbvsr.py

Test runner for upscale_RBVSR_cuda.py.

Copies the first N frames from your real folder and runs the upscaler.

Usage (from your project root):
    python test_rbvsr.py
    python test_rbvsr.py --num 500
    python test_rbvsr.py --src workspaces/inputframes/DSMJ-004 --num 1000 --scale 4
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image


def parse_args():
    p = argparse.ArgumentParser(description="Test runner for upscale_RBVSR_cuda.py")
    p.add_argument(
        "--src",
        default="workspaces/inputframes/DSMJ-004",
        help="Source folder that already contains extracted PNG frames",
    )
    p.add_argument(
        "--num",
        type=int,
        default=1000,
        help="How many frames to copy for the test (default: 1000)",
    )
    p.add_argument(
        "--scale",
        type=int,
        default=4,
        help="Upscale factor (default: 4)",
    )
    p.add_argument(
        "--test-root",
        default="workspaces/test_rbvsr",
        help="Where the temporary test folders will be created",
    )
    p.add_argument(
        "--script",
        default="upscale_RBVSR_cuda.py",
        help="Path to the upscale script",
    )
    return p.parse_args()


def main():
    args = parse_args()

    src_dir = Path(args.src)
    if not src_dir.is_dir():
        print(f"ERROR: source directory does not exist:\n  {src_dir.resolve()}")
        print("Please adjust --src to point to your extracted frames folder.")
        sys.exit(1)

    frames = sorted(
        [f for f in src_dir.iterdir() if f.suffix.lower() == ".png"],
        key=lambda p: p.name,
    )
    if not frames:
        print(f"ERROR: no PNG files found in {src_dir}")
        sys.exit(1)

    n = min(args.num, len(frames))
    print(f"Source        : {src_dir.resolve()}")
    print(f"Total frames  : {len(frames)}")
    print(f"Testing with  : {n} frames")
    print(f"Scale         : {args.scale}x")
    print()

    test_root = Path(args.test_root)
    test_in = test_root / "input"
    test_out = test_root / "output"

    if test_root.exists():
        shutil.rmtree(test_root)
    test_in.mkdir(parents=True)
    test_out.mkdir(parents=True)

    print(f"Copying {n} frames → {test_in} ...")
    for f in frames[:n]:
        shutil.copy2(f, test_in / f.name)
    print("Copy done.\n")

    cmd = [
        sys.executable,
        args.script,
        str(test_in),
        str(test_out),
        str(args.scale),
    ]
    print("Running:", " ".join(cmd))
    print("-" * 60)
    t0 = time.time()
    ret = subprocess.call(cmd)
    elapsed = time.time() - t0
    print("-" * 60)

    if ret != 0:
        print(f"\nERROR: upscale script exited with code {ret}")
        sys.exit(ret)

    out_frames = sorted(test_out.glob("*.png"))
    print(f"\nOutput frames : {len(out_frames)}")
    print(f"Time          : {elapsed:.1f}s  ({n / elapsed:.1f} fps)")

    if len(out_frames) != n:
        print(f"FAIL: expected {n} output frames, got {len(out_frames)}")
        sys.exit(1)

    src_img = Image.open(test_in / frames[0].name)
    dst_img = Image.open(out_frames[0])
    sw, sh = src_img.size
    dw, dh = dst_img.size
    expected = (sw * args.scale, sh * args.scale)

    print(f"First frame   : {sw}x{sh}  →  {dw}x{dh}")
    if (dw, dh) != expected:
        print(f"FAIL: expected resolution {expected}")
        sys.exit(1)

    print("\nTEST PASSED")
    print(f"   Test input  : {test_in.resolve()}")
    print(f"   Test output : {test_out.resolve()}")


if __name__ == "__main__":
    main()
