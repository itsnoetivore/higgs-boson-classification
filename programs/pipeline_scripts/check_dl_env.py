#!/usr/bin/env python3
"""Check whether this machine is qualified to run the deep-learning track.

Usage (from the project root):
    python -m programs.pipeline_scripts.check_dl_env

Exit codes:
    0  GPU-ready: PyTorch CUDA works on this GPU (smoke test passed).
    2  Torch works on CPU only, or the GPU is present but the installed
       wheel has no kernel for it. The DL track would run very slowly
       or not at all on the GPU; see the printed recommendation.
    1  PyTorch is missing or cannot be imported at all.
"""

import sys

INSTALL_DL = 'pip install -e ".[dl]"'


def _gpu_smoke_test(torch) -> tuple[bool, str]:
    try:
        x = torch.randn(512, 256, device="cuda")
        w = torch.randn(256, 128, device="cuda", requires_grad=True)
        loss = (x @ w).square().mean()
        loss.backward()
        torch.cuda.synchronize()
        return True, f"matmul+backward OK (loss={loss.item():.3f})"
    except Exception as exc:  # e.g. "no kernel image is available for execution on the device"
        return False, f"{type(exc).__name__}: {exc}"


def _cpu_smoke_test(torch) -> tuple[bool, str]:
    try:
        torch.manual_seed(37)
        model = torch.nn.Linear(6, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = torch.nn.BCEWithLogitsLoss()
        x = torch.randn(64, 6)
        y = (torch.rand(64, 1) > 0.5).float()
        for _ in range(3):
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        return True, f"3 training steps OK (final loss={loss.item():.3f})"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def main() -> int:
    print("=== Deep-learning environment qualification ===")
    print(f"Python: {sys.version.split()[0]} (project requires >=3.10)")

    try:
        import torch
    except ImportError as exc:
        print(f"\nPyTorch: NOT INSTALLED ({exc})")
        print("Install the project's deep-learning dependencies (the default")
        print("PyTorch wheel for your platform/GPU):")
        print(f"  {INSTALL_DL}")
        print("\nVERDICT: NOT QUALIFIED (exit 1)")
        return 1

    print(f"PyTorch: {torch.__version__} (built CUDA {torch.version.cuda})")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        capability = f"sm_{props.major}{props.minor}"
        vram_gb = props.total_memory / 1024**3
        print(f"GPU: {props.name} | capability {capability} | VRAM {vram_gb:.1f} GB")
        ok, detail = _gpu_smoke_test(torch)
        print(f"GPU smoke test: {detail}")
        if ok:
            print("\nVERDICT: QUALIFIED — GPU-ready for the deep-learning track (exit 0)")
            return 0
        print("The installed wheel has no working kernel for this GPU.")
        print("Install a PyTorch build that includes kernels for this GPU's")
        print("architecture and matches your driver, then re-run this check:")
        print(f"  {INSTALL_DL}")
        cpu_ok, cpu_detail = _cpu_smoke_test(torch)
        print(f"CPU fallback smoke test: {cpu_detail}")
        print("\nVERDICT: CPU-ONLY FALLBACK (exit 2)")
        return 2

    print("CUDA: not available (no compatible GPU detected by torch)")
    cpu_ok, cpu_detail = _cpu_smoke_test(torch)
    print(f"CPU smoke test: {cpu_detail}")
    if not cpu_ok:
        print("\nVERDICT: NOT QUALIFIED — torch is installed but even CPU compute fails (exit 1)")
        return 1
    print("The deep-learning track will run on CPU: expect roughly 5+ days for the")
    print("full screening + training schedule, versus hours on a supported GPU.")
    print("For a much faster result on this machine, prefer the tree pipeline")
    print("(`python -m programs.pipeline_scripts.run_pipeline`).")
    print("\nVERDICT: CPU-ONLY (exit 2)")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
