"""Pi0.5 native 224 preprocessing; outer square crop is already done by caller."""

import torch
import torch.nn.functional as F


def resize_pi05(images):
    if images.shape[-3:] != (3, 320, 320) or images.dtype != torch.uint8:
        raise ValueError("Pi0.5 receives the same uint8 physical-eye 320-square crops")
    # Native OpenPI resize_with_pad_torch: square -> bilinear -> uint8 rounding,
    # then the native [-1,1] pixel normalization. No center recrop/eye swap.
    resized = F.interpolate(images.float(), size=(224, 224), mode="bilinear", align_corners=False)
    return resized.round().clamp(0, 255).to(torch.uint8).float() / 127.5 - 1
