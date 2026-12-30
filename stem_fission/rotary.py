# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Rotary position embeddings shared by the encoder and the separator."""

import torch
from torch import Tensor


def rotary_embedding(angles: Tensor) -> Tensor:
    """Returns the complex numbers that rotate by ``angles`` [length, head_dim / 2]."""
    return torch.polar(torch.ones_like(angles), angles)


def apply_rotary(x: Tensor, rotary: Tensor) -> Tensor:
    """Rotate adjacent pairs using a complex embedding or its real view.

    The encoder and separator pass the real view so compiled blocks have no
    complex inputs. Eager execution can still use the native complex multiply.
    """
    pairs = x.float().unflatten(-1, (-1, 2))
    if torch.compiler.is_compiling():
        # Inductor can fuse the FP32 arithmetic and the casts.
        real, imag = pairs.unbind(-1)
        cos, sin = (torch.view_as_real(rotary) if rotary.is_complex() else rotary).unbind(-1)
        rotated = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    else:
        if not rotary.is_complex():
            rotary = torch.view_as_complex(rotary)
        rotated = torch.view_as_real(torch.view_as_complex(pairs) * rotary)
    return rotated.flatten(-2).type_as(x)
