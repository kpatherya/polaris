"""Pick a torch device."""

from __future__ import annotations


def resolve_device(device: str) -> str:
    """Map "auto" to cuda, mps or cpu, whichever is available."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
