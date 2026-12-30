"""Capture residual-stream vectors at the final prompt token."""

from __future__ import annotations

import math

import torch


def layer_indices(n_blocks: int, fractions) -> list[int]:
    return [math.ceil(f * n_blocks) - 1 for f in fractions]


class ResidualCapture:
    """Context manager. Stores each chosen block's output at the last position, before the final norm."""

    def __init__(self, blocks, indices: list[int]):
        self.blocks, self.indices = blocks, indices
        self.vectors: dict[int, torch.Tensor] = {}
        self._handles: list = []

    def _hook(self, index: int):
        def save(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if index in self.vectors:
                raise RuntimeError("hook fired twice: only one forward pass may run inside the capture")
            self.vectors[index] = hidden[0, -1].detach().clone().to("cpu", torch.float32)

        return save

    def __enter__(self):
        try:
            for i in self.indices:
                self._handles.append(self.blocks[i].register_forward_hook(self._hook(i)))
        except BaseException:
            self.close()
            raise
        return self

    def close(self) -> None:
        while self._handles:
            self._handles.pop().remove()

    def __exit__(self, *_exc) -> None:
        self.close()
