# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""4-bit matrices of a lokal-n1 checkpoint (attention, token tables).

A matrix is stored as `codes4` (two codes per byte, first in the low nibble)
and `scale` (bf16, one per `group` values of a row): value = (code - 8) * scale.
Projections run on Humming's dense uint4 kernel; the input table is gathered
and expanded per step.
"""

import json

import torch
from torch import nn

import vllm.envs as envs


def nibbles(codes4: torch.Tensor) -> torch.Tensor:
    """`[R, K / 2]` bytes -> `[R, K]` int32 codes."""
    return (
        torch.stack((codes4 & 15, codes4 >> 4), -1)
        .view(codes4.shape[0], -1)
        .to(torch.int32)
    )


def quantize4(weight: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A small bf16 matrix -> int32 codes and bf16 scales of the file's format
    (lowest squared error over 12 scale sizes and both signs per group)."""
    rows, dim = weight.shape
    x = weight.float().view(rows, dim // group, group)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-20)
    best = torch.full(x.shape[:-1], float("inf"), device=x.device)
    codes = torch.zeros(x.shape, dtype=torch.int32, device=x.device)
    scales = torch.zeros(x.shape[:-1], dtype=torch.bfloat16, device=x.device)
    for fac in torch.linspace(0.5, 1.05, 12).tolist():
        for sign in (1.0, -1.0):
            s = (sign * amax * fac / 7).to(torch.bfloat16)
            u = torch.round(x / s.float()).clamp_(-8, 7)
            err = ((u * s.float() - x) ** 2).sum(-1)
            better = err < best
            best = torch.where(better, err, best)
            codes = torch.where(better[..., None], u.to(torch.int32) + 8, codes)
            scales = torch.where(better, s[..., 0], scales)
    return codes.view(rows, dim), scales


class Dense4:
    """`x @ W.T` with `W` a 4-bit matrix (int32 codes `[N, K]`, bf16 scales
    `[N, K / group]`), on Humming's dense kernel."""

    def __init__(self, packed: torch.Tensor, scales: torch.Tensor, dim: int):
        """`packed`: Humming-packed uint4 codes of a `[N, dim]` matrix."""
        from humming.config import GemmType
        from humming.schema import HummingInputSchema, HummingWeightSchema
        from humming.transform import prepare_and_transform_humming_tensors
        from humming.tune import get_heuristics_config

        from vllm.utils.humming import create_humming_locks

        rows = scales.shape[0]
        schema = HummingWeightSchema(
            b_dtype="uint4",
            bs_dtype="bfloat16",
            weight_scale_group_size=dim // scales.shape[1],
        )
        schema, tensors = schema.convert_humming(
            tensors={"weight": packed, "weight_scale": scales.contiguous()},
            shape_n_stacks=[rows],
            shape_k_stacks=[dim],
            param_dtype=torch.bfloat16,
        )
        self.config, self.tensors = prepare_and_transform_humming_tensors(
            tensors=tensors,
            shape_n=rows,
            shape_k=dim,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            input_schema=HummingInputSchema(),
            weight_schema=schema,
            torch_dtype=torch.bfloat16,
            device=scales.device,
        )
        tuning = get_heuristics_config(
            layer_config=self.config,
            use_f16_accum=False,
            use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
            gemm_type=GemmType.DENSE,
        )
        for _, _, kernel_config in tuning:
            # Stream-K changes the result from run to run.
            kernel_config["use_stream_k"] = False
        self.tuning = json.dumps(tuning)
        self.compute = json.dumps(
            {
                "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
                "use_f16_accum": False,
                "gemm_type": GemmType.DENSE.value,
            }
        )
        self.locks = create_humming_locks(scales.device)
        self.rows = rows

    def __call__(
        self, x: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        from humming.forward import humming_forward

        x = x.reshape(-1, x.shape[-1]).contiguous()
        if out is None:
            out = torch.empty(
                (x.shape[0], self.rows), dtype=torch.bfloat16, device=x.device
            )
        humming_forward(
            self.config,
            inputs=x,
            weight=self.tensors["weight"],
            weight_scale=self.tensors.get("weight_scale"),
            outputs=out,
            locks=self.locks,
            compute_config=self.compute,
            tuning_config=self.tuning,
        )
        return out

    @classmethod
    def from_codes(
        cls, codes: torch.Tensor, scales: torch.Tensor
    ) -> "Dense4":
        """int32 codes `[N, K]` and bf16 scales."""
        from humming.ops import pack_weight

        return cls(pack_weight(codes.contiguous(), 4), scales, codes.shape[1])

    @classmethod
    def from_file(cls, parts: list[tuple[torch.Tensor, torch.Tensor]]) -> "Dense4":
        """Row-stacked `(codes4, scale)` pairs of the file."""
        from humming.ops import pack_weight

        codes4 = torch.cat([c for c, _ in parts])
        packed = torch.cat(
            [
                pack_weight(nibbles(codes4[a : a + 16384]).contiguous(), 4)
                for a in range(0, codes4.shape[0], 16384)
            ]
        )
        scales = torch.cat([s for _, s in parts])
        return cls(packed, scales, codes4.shape[1] * 2)


class Embed4(nn.Module):
    """The 4-bit input token table: rows gathered and expanded per step."""

    def __init__(self) -> None:
        super().__init__()
        self.codes: torch.Tensor | None = None
        self.scales: torch.Tensor | None = None

    def set(self, codes4: torch.Tensor, scale: torch.Tensor) -> None:
        self.codes, self.scales = codes4, scale
        self.group = codes4.shape[1] * 2 // scale.shape[1]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        assert self.codes is not None and self.scales is not None
        flat = ids.reshape(-1)
        c = self.codes[flat]
        levels = torch.stack((c & 15, c >> 4), -1).view(flat.shape[0], -1, self.group)
        out = (levels.to(torch.bfloat16) - 8) * self.scales[flat].unsqueeze(-1)
        return out.view(*ids.shape, -1)


class Head4(nn.Module):
    """The 4-bit output token table; fp32 logits. One GPU (no tensor parallel)."""

    tp_size = 1

    def __init__(self) -> None:
        super().__init__()
        self.dense: Dense4 | None = None

    def set(self, codes4: torch.Tensor, scale: torch.Tensor) -> None:
        self.dense = Dense4.from_file([(codes4, scale)])

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self.dense is not None
        return self.dense(hidden).float().view(*hidden.shape[:-1], -1)
