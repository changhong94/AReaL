# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager

import torch


@contextmanager
def stage_activations(hidden_size, logger, device_type="npu"):
    moved = 0

    def pack(t):
        nonlocal moved
        if (
            type(t) is torch.Tensor
            and t.device.type == device_type
            and t.ndim == 3
            and t.shape[-1] == hidden_size
            and t.requires_grad
            and not t.is_leaf
            and t.is_contiguous()
            and t.is_floating_point()
        ):
            moved += t.numel() * t.element_size()
            return t.device, t.detach().to("cpu", copy=True)
        return t.detach()

    def unpack(item):
        if isinstance(item, tuple):
            device, value = item
            return value.to(device)
        return item

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield
    logger.info("CHECKPOINT_HOST_SAVED_BYTES %d", moved)
