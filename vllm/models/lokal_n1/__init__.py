# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""lokal-n1 (`LokalN1ForConditionalGeneration`), built on the Inkling 2 kernels."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import LokalN1ForConditionalGeneration

__all__ = ["LokalN1ForConditionalGeneration"]


def __getattr__(name: str):
    if name == "LokalN1ForConditionalGeneration":
        from .model import LokalN1ForConditionalGeneration

        return LokalN1ForConditionalGeneration
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
