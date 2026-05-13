"""
Export the fine-tuned CLIP visual encoder to ONNX and benchmark it.

Run once before building the Docker image:
    python scripts/export_onnx.py [--force]

Output: artifacts/clip_visual.onnx
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

OUT_PATH = config.ARTIFACTS_DIR / "clip_visual.onnx"
OPSET    = 17
WARMUP   = 10
RUNS     = 200


def load_visual() -> torch.nn.Module:
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(
        config.MODEL_NAME, pretrained=config.PRETRAINED
    )
    ckpt = torch.load(config.CLIP_MODEL_PATH, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model.visual


def export(visual: torch.nn.Module) -> None:
    dummy = torch.zeros(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    print(f"Exporting → {OUT_PATH}")
    torch.onnx.export(
        visual, dummy, str(OUT_PATH),
        input_names=["pixel_values"],
        output_names=["image_features"],
        dynamic_axes={"pixel_values": {0: "batch"}, "image_features": {0: "batch"}},
        opset_version=OPSET,
        do_constant_folding=True,
    )
    print(f"  Size: {OUT_PATH.stat().st_size / 1e6:.1f} MB")


def verify(visual: torch.nn.Module) -> None:
    import onnx, onnxruntime as ort

    onnx.checker.check_model(str(OUT_PATH))

    dummy = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    with torch.no_grad():
        pt = F.normalize(visual(dummy), dim=-1).numpy()

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
        if "CUDAExecutionProvider" in ort.get_available_providers() \
        else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(OUT_PATH), providers=providers)
    ort_out = sess.run(["image_features"], {"pixel_values": dummy.numpy()})[0]
    ort_out = ort_out / np.linalg.norm(ort_out, axis=-1, keepdims=True)

    diff = float(np.abs(pt - ort_out).max())
    assert diff < 1e-4, f"Outputs diverged: max_diff={diff}"
    print(f"  Numerical check passed (max_diff={diff:.2e})")


def benchmark(visual: torch.nn.Module) -> None:
    import onnxruntime as ort

    dummy_np = np.random.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE).astype(np.float32)
    dummy_pt = torch.from_numpy(dummy_np)

    cuda_avail = "CUDAExecutionProvider" in ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda_avail \
        else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(OUT_PATH), providers=providers)

    # Warmup both
    for _ in range(WARMUP):
        with torch.no_grad():
            visual(dummy_pt)
        sess.run(["image_features"], {"pixel_values": dummy_np})

    # PyTorch
    t0 = time.perf_counter()
    for _ in range(RUNS):
        with torch.no_grad():
            F.normalize(visual(dummy_pt), dim=-1)
    pt_ms = (time.perf_counter() - t0) / RUNS * 1000

    # ONNX Runtime
    t0 = time.perf_counter()
    for _ in range(RUNS):
        o = sess.run(["image_features"], {"pixel_values": dummy_np})[0]
        o / np.linalg.norm(o, axis=-1, keepdims=True)
    ort_ms = (time.perf_counter() - t0) / RUNS * 1000

    provider_label = "CUDA" if cuda_avail else "CPU"
    print(f"\n{'─'*44}")
    print(f"  Provider        ORT {provider_label}")
    print(f"  PyTorch         {pt_ms:6.2f} ms / image")
    print(f"  ONNX Runtime    {ort_ms:6.2f} ms / image")
    print(f"  Speedup         {pt_ms/ort_ms:.2f}×")
    print(f"{'─'*44}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Re-export even if file exists")
    args = ap.parse_args()

    if OUT_PATH.exists() and not args.force:
        print(f"ONNX already exists at {OUT_PATH}. Use --force to re-export.")
        print("Running benchmark only …\n")
        visual = load_visual()
        verify(visual)
        benchmark(visual)
    else:
        visual = load_visual()
        export(visual)
        verify(visual)
        benchmark(visual)
