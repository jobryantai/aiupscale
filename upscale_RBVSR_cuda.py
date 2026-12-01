#!/usr/bin/env python3
"""
upscale_RBVSR_cuda.py  –  Direct RealBasicVSRNet inference on RTX 5090 (sm_120)
"""

from __future__ import annotations

import glob
import importlib.util
import inspect
import os
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# ============================================================
# Compatibility Shims for Newer / Missing Optional Dependencies
# ============================================================
if "diffusers.pipelines.paint_by_example" not in sys.modules:
    stub_mod = types.ModuleType("diffusers.pipelines.paint_by_example")
    stub_mod.__file__ = __file__
    stub_mod.PaintByExampleImageEncoder = type("PaintByExampleImageEncoder", (), {})
    stub_mod.PaintByExamplePipeline = type("PaintByExamplePipeline", (), {})
    sys.modules["diffusers.pipelines.paint_by_example"] = stub_mod

try:
    import huggingface_hub  # noqa: E402
    if not hasattr(huggingface_hub, "cached_download"):
        huggingface_hub.cached_download = getattr(
            huggingface_hub, "hf_hub_download", lambda *args, **kwargs: None
        )
except ImportError:
    pass

try:
    import transformers.utils as _tf_utils  # noqa: E402
    if not hasattr(_tf_utils, "FLAX_WEIGHTS_NAME"):
        _tf_utils.FLAX_WEIGHTS_NAME = "flax_model.msgpack"
except ImportError:
    pass

if "mmcv._ext" not in sys.modules:
    ext_stub = types.ModuleType("mmcv._ext")
    ext_stub.__file__ = __file__
    ext_stub.__spec__ = importlib.util.spec_from_loader("mmcv._ext", loader=None)
    ext_stub.__getattr__ = lambda _name: (lambda *args, **kwargs: None)
    sys.modules["mmcv._ext"] = ext_stub

# ============================================================
# Paths & Settings
# ============================================================
CHECKPOINT = Path("RealBasicVSR/checkpoints/RealBasicVSR_x4.pth")
LOCAL_CONFIG = Path("RealBasicVSR/configs/realbasicvsr_x4.py")
MAX_SEQ_LEN = int(os.environ.get("RBVSR_MAX_SEQ_LEN", "16"))  # lower if you get CUDA OOM
AMP_DTYPE = os.environ.get("RBVSR_AMP_DTYPE", "bfloat16")  # options: "none" (fp32), "bfloat16", "float16"
SAVE_WORKERS = int(os.environ.get("RBVSR_SAVE_WORKERS", "8"))  # parallel PNG writer threads
LOG_CHUNK_TIMING = os.environ.get("RBVSR_CHUNK_TIMING", "1").lower() not in ("0", "false", "no", "off")
# ============================================================


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    mins, rem = divmod(sec, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:d}:{mins:02d}:{rem:02d}"
    return f"{mins:02d}:{rem:02d}"


def render_progress_bar(done: int, total: int, elapsed: float, width: int = 30) -> None:
    ratio = min(max(done / max(total, 1), 0.0), 1.0)
    filled = int(round(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    fps = done / max(elapsed, 1e-6)
    remaining = max(total - done, 0)
    eta_str = _format_eta(remaining / max(fps, 1e-6)) if done > 0 and remaining > 0 else "00:00"
    line = f"\r[{bar}] {ratio * 100:5.1f}% ({done}/{total}) | {fps:4.2f} fps | ETA {eta_str}"
    sys.stdout.write(line)
    sys.stdout.flush()


def check_files() -> None:
    if not CHECKPOINT.exists():
        log(f"[RBVSR] ERROR: checkpoint not found -> {CHECKPOINT}")
        log("        Download it first.")
        sys.exit(1)


def _exec_module_from_file(full_name: str, file_path: Path, is_pkg: bool = False):
    if full_name in sys.modules:
        return sys.modules[full_name]
    search_locations = [str(file_path.parent)] if is_pkg else None
    spec = importlib.util.spec_from_file_location(
        full_name,
        str(file_path),
        submodule_search_locations=search_locations,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_stub_package(full_name: str, pkg_dir: Path):
    if full_name in sys.modules:
        return sys.modules[full_name]
    pkg = types.ModuleType(full_name)
    pkg.__file__ = str(pkg_dir / "__init__.py")
    pkg.__path__ = [str(pkg_dir)]
    pkg.__package__ = full_name
    pkg.__spec__ = importlib.util.spec_from_loader(
        full_name, loader=None, is_package=True
    )
    sys.modules[full_name] = pkg
    return pkg


def _load_realbasicvsr_net_class():
    """Load RealBasicVSRNet directly with package stubs to avoid mmcv._ext."""
    import mmagic

    editors_dir = Path(mmagic.__file__).parent / "models" / "editors"
    basicvsr_dir = editors_dir / "basicvsr"
    rbvsr_dir = editors_dir / "real_basicvsr"

    _ensure_stub_package("mmagic.models", editors_dir.parent)
    _ensure_stub_package("mmagic.models.editors", editors_dir)
    bvsr_pkg = _ensure_stub_package("mmagic.models.editors.basicvsr", basicvsr_dir)
    rbvsr_pkg = _ensure_stub_package("mmagic.models.editors.real_basicvsr", rbvsr_dir)

    bvsr_net_file = basicvsr_dir / "basicvsr_net.py"
    if bvsr_net_file.exists():
        bvsr_net_mod = _exec_module_from_file(
            "mmagic.models.editors.basicvsr.basicvsr_net", bvsr_net_file
        )
        setattr(bvsr_pkg, "basicvsr_net", bvsr_net_mod)

    rbvsr_net_file = rbvsr_dir / "real_basicvsr_net.py"
    if not rbvsr_net_file.exists():
        raise FileNotFoundError(f"Could not find {rbvsr_net_file}")

    rbvsr_net_mod = _exec_module_from_file(
        "mmagic.models.editors.real_basicvsr.real_basicvsr_net", rbvsr_net_file
    )
    setattr(rbvsr_pkg, "real_basicvsr_net", rbvsr_net_mod)
    return rbvsr_net_mod.RealBasicVSRNet


def _extract_model_cfg_from_local_config() -> dict:
    """Best-effort extraction of generator model kwargs from RealBasicVSR/configs/realbasicvsr_x4.py."""
    if not LOCAL_CONFIG.exists():
        return {}
    try:
        ns: dict = {}
        exec(LOCAL_CONFIG.read_text(), ns)  # noqa: S102
        model_cfg = ns.get("model")
        if isinstance(model_cfg, dict):
            gen_cfg = model_cfg.get("generator", model_cfg)
            if isinstance(gen_cfg, dict):
                return {k: v for k, v in gen_cfg.items() if k not in ("type", "spynet_pretrained")}
    except Exception as exc:
        log(f"Note: could not parse {LOCAL_CONFIG} ({exc}); using default constructor kwargs.")
    return {}


def _extract_state_dict(ckpt_obj: object) -> dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict):
        for key in ("state_dict", "params", "params_ema", "model", "generator"):
            if key in ckpt_obj and isinstance(ckpt_obj[key], dict):
                ckpt_obj = ckpt_obj[key]
                break
    if not isinstance(ckpt_obj, dict):
        raise RuntimeError(f"Unsupported checkpoint format: {type(ckpt_obj)}")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in ckpt_obj.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k
        for prefix in ("generator.", "module.", "net_g."):
            if nk.startswith(prefix):
                nk = nk[len(prefix) :]
        cleaned[nk] = v
    return cleaned


def load_model(device: str):
    """Instantiate RealBasicVSRNet and load RealBasicVSR_x4.pth weights."""
    t0 = time.time()
    RealBasicVSRNet = _load_realbasicvsr_net_class()
    sig = inspect.signature(RealBasicVSRNet.__init__)
    accepted_params = set(sig.parameters.keys()) - {"self"}

    cfg_kwargs = _extract_model_cfg_from_local_config()
    init_kwargs: dict = {}
    for k, v in cfg_kwargs.items():
        if k in accepted_params:
            init_kwargs[k] = v

    if "spynet_pretrained" in accepted_params:
        init_kwargs["spynet_pretrained"] = None
    if "mid_channels" in accepted_params and "mid_channels" not in init_kwargs:
        init_kwargs["mid_channels"] = 64
    if "num_blocks" in accepted_params and "num_blocks" not in init_kwargs:
        init_kwargs["num_blocks"] = 20

    log(f"Instantiating RealBasicVSRNet with kwargs: {init_kwargs}")
    net = RealBasicVSRNet(**init_kwargs)

    log(f"Loading checkpoint from {CHECKPOINT}...")
    ckpt = torch.load(str(CHECKPOINT), map_location="cpu")
    state_dict = _extract_state_dict(ckpt)
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    log(
        f"Checkpoint loaded in {time.time() - t0:.1f}s "
        f"(total_ckpt_keys={len(state_dict)}, missing={len(missing)}, unexpected={len(unexpected)})."
    )

    net.to(device)
    net.eval()
    return net


def save_frame(img: np.ndarray, path: str) -> None:
    Image.fromarray(img).save(path, compress_level=1)


def _tensor_to_uint8_hwc(tensor_or_arr: object) -> np.ndarray:
    if isinstance(tensor_or_arr, torch.Tensor):
        arr = tensor_or_arr.detach().float().cpu().numpy()
    else:
        arr = np.asarray(tensor_or_arr)

    if arr.ndim == 4:  # (B, C, H, W)
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))

    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return arr



def _get_autocast_dtype(device: str) -> torch.dtype | None:
    if device != "cuda":
        return None
    mode = str(AMP_DTYPE).strip().lower()
    if mode in ("none", "fp32", "float32", "off", "false", "0"):
        return None
    if mode in ("bf16", "bfloat16"):
        return torch.bfloat16
    if mode in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"Unsupported AMP_DTYPE={AMP_DTYPE!r}")

def _load_chunk_tensor(chunk: list[str], device: str) -> torch.Tensor:
    imgs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in chunk]
    return torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2).unsqueeze(0).to(device)


@torch.no_grad()
def upscale_sequence(
    model,
    frame_paths: list[str],
    output_dir: str,
    device: str,
    max_seq_len: int = 16,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    total = len(frame_paths)
    t0 = time.time()
    processed = 0

    chunks = [frame_paths[i : i + max_seq_len] for i in range(0, total, max_seq_len)]
    render_progress_bar(0, total, 0.0)

    with ThreadPoolExecutor(max_workers=1) as prefetch_pool, ThreadPoolExecutor(
        max_workers=max(1, SAVE_WORKERS)
    ) as save_pool:
        next_future = prefetch_pool.submit(_load_chunk_tensor, chunks[0], device)

        for c_idx, chunk in enumerate(chunks):
            seq = next_future.result()
            if c_idx + 1 < len(chunks):
                next_future = prefetch_pool.submit(_load_chunk_tensor, chunks[c_idx + 1], device)

            if device == "cuda":
                torch.cuda.synchronize()
            t_gpu0 = time.perf_counter()

            amp_dtype = _get_autocast_dtype(device)
            if amp_dtype is not None:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    try:
                        preds = model(seq, loop_index=1)
                    except TypeError:
                        preds = model(seq)
            else:
                try:
                    preds = model(seq, loop_index=1)
                except TypeError:
                    preds = model(seq)

            if isinstance(preds, dict):
                preds = preds.get("outputs", next(iter(preds.values())))
            if isinstance(preds, (list, tuple)):
                preds = preds[-1]

            # Convert all frames in the chunk to uint8 HWC before parallel disk writes
            items: list[tuple[np.ndarray, str]] = []
            for idx, src in enumerate(chunk):
                name = os.path.basename(src)
                dst = os.path.join(output_dir, name)
                frame_pred = (
                    preds[0, idx] if isinstance(preds, torch.Tensor) and preds.ndim == 5 else preds[idx]
                )
                items.append((_tensor_to_uint8_hwc(frame_pred), dst))

            # Free GPU tensor promptly before waiting on PNG writes
            del seq, preds
            if device == "cuda":
                torch.cuda.synchronize()
            gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0

            t_save0 = time.perf_counter()
            futures = [save_pool.submit(save_frame, img, dst) for img, dst in items]
            for fut in futures:
                fut.result()
                processed += 1
                render_progress_bar(processed, total, time.time() - t0)
            save_ms = (time.perf_counter() - t_save0) * 1000.0

            if LOG_CHUNK_TIMING:
                chunk_fps = len(chunk) / max((gpu_ms + save_ms) / 1000.0, 1e-6)
                sys.stdout.write(
                    f"\n[chunk {c_idx + 1}/{len(chunks)} | n={len(chunk)}] "
                    f"gpu={gpu_ms:.0f}ms save={save_ms:.0f}ms ({chunk_fps:.2f} fps)\n"
                )
                sys.stdout.flush()
                render_progress_bar(processed, total, time.time() - t0)

    sys.stdout.write("\n")
    sys.stdout.flush()


def main() -> None:
    global MAX_SEQ_LEN, SAVE_WORKERS
    _parser = argparse.ArgumentParser(add_help=False)
    _parser.add_argument('--max-seq-len', type=int, default=MAX_SEQ_LEN)
    _parser.add_argument('--save-workers', type=int, default=SAVE_WORKERS)
    _known, _rem = _parser.parse_known_args(sys.argv[1:])
    MAX_SEQ_LEN = _known.max_seq_len
    SAVE_WORKERS = _known.save_workers
    sys.argv = [sys.argv[0]] + _rem
    if len(sys.argv) < 3:
        print("Usage: python upscale_RBVSR_cuda.py <input_dir> <output_dir> [scale]")
        sys.exit(1)

    input_dir = sys.argv[1]
    output_dir = sys.argv[2]

    check_files()

    all_frames = sorted(glob.glob(os.path.join(input_dir, "*.png")))
    if not all_frames:
        all_frames = sorted(glob.glob(os.path.join(input_dir, "*.PNG")))
    if not all_frames:
        log(f"[RBVSR] ERROR: No PNG frames found in {input_dir}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    existing = {os.path.basename(p) for p in glob.glob(os.path.join(output_dir, "*.png"))}
    frames = [f for f in all_frames if os.path.basename(f) not in existing]

    log(f"[RBVSR] Total frames : {len(all_frames)}")
    log(f"[RBVSR] Already done : {len(existing)}")
    log(f"[RBVSR] Remaining    : {len(frames)}")
    log(f"[RBVSR] max_seq_len  : {MAX_SEQ_LEN}")
    log(f"[RBVSR] amp_dtype    : {AMP_DTYPE}")
    log(f"[RBVSR] save_workers : {SAVE_WORKERS}")

    if not frames:
        log("[RBVSR] Nothing left to do.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"[RBVSR] Device       : {device}")
    if device == "cuda":
        log(f"[RBVSR] GPU          : {torch.cuda.get_device_name(0)}")

    log("[RBVSR] Loading RealBasicVSRNet...")
    model = load_model(device)
    log("[RBVSR] Model loaded. Starting inference...")

    upscale_sequence(model, frames, output_dir, device, max_seq_len=MAX_SEQ_LEN)

    log(f"[RBVSR] Finished -> {output_dir}")


if __name__ == "__main__":
    main()
