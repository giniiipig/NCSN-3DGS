"""Check the active PyTorch environment without installing anything."""

import sys


def main():
    print(f"Python: {sys.executable} ({sys.version.split()[0]})", flush=True)
    try:
        import torch
    except (ImportError, OSError) as error:
        print(f"PyTorch import failed: {error}", file=sys.stderr)
        return 1

    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch build CUDA: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA device count: {torch.cuda.device_count()}")
    try:
        values = torch.tensor([1.0, 2.0, 3.0], device="cuda:0", requires_grad=True)
        loss = values.square().sum()
        loss.backward()
        torch.cuda.synchronize()
        result = loss.item()
        gradient = values.grad.tolist()
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA forward: {result} (expected 14.0)")
        print(f"CUDA gradient: {gradient} (expected [2.0, 4.0, 6.0])")
        cuda_ok = result == 14.0 and gradient == [2.0, 4.0, 6.0]
    except RuntimeError as error:
        print(f"CUDA tensor check failed: {error}")
        cuda_ok = False

    try:
        import numpy as np

        print(f"NumPy: {np.__version__}")
        result = torch.from_numpy(np.array([1.0, 2.0, 3.0])).numpy().sum().item()
        print(f"NumPy round trip: {result} (expected 6.0)")
        numpy_ok = result == 6.0
    except (ImportError, RuntimeError) as error:
        print(f"NumPy round trip failed: {error}")
        numpy_ok = False

    return 0 if cuda_ok and numpy_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
