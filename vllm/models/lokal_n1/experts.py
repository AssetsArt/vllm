# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""lokal-n1 experts: per layer, `p` experts in 3 bits and `e` in 2 bits.

File tensors per layer `L` (`lean.layers.L.`): `{p,e}_ids` (the experts' ids
among the original 128), `{p,e}.router` (their router rows), and
`{p,e}.{w13,w2}.{codes,scale}`: bit-packed codes (first value in the lowest
bits), value = (code - 2^(bits-1)) * scale, one bf16 scale per 64 values of a
row; `w13` rows are the gate rows, then the up rows. The router keeps the
original 128 ids; the missing experts get a bias of -1e4.
"""

import json

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.models.inkling2.nvidia.ops.moe import combine
from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts, swiglu
from vllm.triton_utils import tl, triton

# Up to this many rows (tokens x top-k), one kernel groups both parts' rows.
FAST_ROWS = 128
MISSING_BIAS = -1.0e4


@triton.jit
def _group_part(local, ar, Sorted, Expert, Num, NE: tl.constexpr, M: tl.constexpr):
    """One part's rows grouped by expert, each expert padded to whole blocks
    of `M` rows (the layout of `moe_align_block_size`). `Sorted` already holds
    the padding value."""
    valid = local >= 0
    same = (local[:, None] == local[None, :]) & valid[None, :]
    rank = tl.sum((same & (ar[None, :] < ar[:, None])).to(tl.int32), axis=1)
    e = tl.arange(0, NE)
    hit = local[None, :] == e[:, None]
    blocks = (tl.sum(hit.to(tl.int32), axis=1) + (M - 1)) // M
    first = (tl.cumsum(blocks, axis=0) - blocks) * M
    pos = tl.sum(tl.where(hit, first[:, None], 0), axis=0) + rank
    tl.store(Sorted + pos, ar, mask=valid)
    tl.store(Expert + pos // M, local, mask=valid)
    tl.store(Num, tl.sum(blocks, axis=0) * M)


@triton.jit
def _group_kernel(
    Ids,
    PMap,
    EMap,
    Sorted,
    Expert,
    Num,
    R,
    RP: tl.constexpr,
    NE: tl.constexpr,
    M: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
):
    ar = tl.arange(0, RP)
    ids = tl.load(Ids + ar, mask=ar < R, other=-1)
    ok = ids >= 0
    safe = tl.where(ok, ids, 0)
    _group_part(tl.where(ok, tl.load(PMap + safe), -1), ar, Sorted, Expert, Num, NE, M)
    _group_part(
        tl.where(ok, tl.load(EMap + safe), -1),
        ar,
        Sorted + S,
        Expert + B,
        Num + 1,
        NE,
        M,
    )


def _unpack(b: torch.Tensor, bits: int) -> torch.Tensor:
    """File bytes `[..., B]` -> int32 codes `[..., B * 8 / bits]`."""
    per = {2: 4, 3: 8}[bits]
    nb = per * bits // 8
    w = b.reshape(*b.shape[:-1], -1, nb).to(torch.int32)
    word = w[..., 0]
    for j in range(1, nb):
        word = word | (w[..., j] << (8 * j))
    return torch.stack(
        [(word >> (bits * i)) & (2**bits - 1) for i in range(per)], -1
    ).reshape(*b.shape[:-1], -1)


def _interleave(x: torch.Tensor) -> torch.Tensor:
    """`[gate rows, up rows]` -> gate and up rows alternating (vLLM's SwiGLU)."""
    half = x.shape[1] // 2
    return torch.stack((x[:, :half], x[:, half:]), 2).flatten(1, 2)


class _Part:
    """One group of experts of a layer, all at the same bit width, on
    Humming's indexed (MoE) kernel."""

    def __init__(self, stored: dict[str, torch.Tensor], part: str, bits: int, shapes):
        from humming.ops import pack_weight
        from humming.schema import HummingWeightSchema

        from vllm.utils.humming import (
            GemmType,
            HummingInputSchema,
            get_heuristics_config,
            prepare_and_transform_humming_tensors,
        )

        self.configs, self.tensors, self.tunings, self.tuning_strs = {}, {}, {}, {}
        for name, (n, k) in zip(("w13", "w2"), shapes):
            codes = stored.pop(f"{part}.{name}.codes")
            scale = stored.pop(f"{part}.{name}.scale")
            num_experts = codes.shape[0]
            packed = []
            for a in range(0, num_experts, 8):
                c = _unpack(codes[a : a + 8], bits)
                if name == "w13":
                    c = _interleave(c)
                packed.append(pack_weight(c.contiguous(), bits))
            if name == "w13":
                scale = _interleave(scale)
            del codes
            schema = HummingWeightSchema(
                b_dtype=f"uint{bits}", bs_dtype="bfloat16", weight_scale_group_size=64
            )
            schema, tensors = schema.convert_humming(
                tensors={"weight": torch.cat(packed), "weight_scale": scale.contiguous()},
                shape_n_stacks=[n],
                shape_k_stacks=[k],
                param_dtype=torch.bfloat16,
                num_experts=num_experts,
            )
            del packed
            config, tensors = prepare_and_transform_humming_tensors(
                tensors=tensors,
                shape_n=n,
                shape_k=k,
                pad_n_to_multiple=256,
                pad_k_to_multiple=128,
                input_schema=HummingInputSchema(),
                weight_schema=schema,
                num_experts=num_experts,
                torch_dtype=torch.bfloat16,
                device=scale.device,
            )
            tuning = get_heuristics_config(
                layer_config=config,
                use_f16_accum=False,
                use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
                gemm_type=GemmType.INDEXED,
            )
            for _, _, kernel_config in tuning:
                # Stream-K's bf16 atomics change the result from run to run.
                kernel_config["use_stream_k"] = False
            self.configs[name], self.tensors[name] = config, tensors
            self.tunings[name], self.tuning_strs[name] = tuning, json.dumps(tuning)
        self.num_experts = num_experts
        self.compute_config = json.dumps(
            {
                "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
                "use_f16_accum": False,
                "gemm_type": GemmType.INDEXED.value,
            }
        )
        self.locks = torch.zeros(2048, dtype=torch.int32, device=scale.device)

    def block_m(self, name: str, rows: int) -> int:
        for lower, upper, config in self.tunings[name]:
            if lower < rows <= upper:
                return config["block_shape"][0]
        return 64

    def gemm_into(self, name, inputs, out, alignment, top_k, valid_rows):
        """Writes the rows of `out` whose expert is in this part."""
        from vllm.utils.humming import humming_forward

        tensors = self.tensors[name]
        sorted_ids, expert_ids, num_tokens_padded = alignment
        return humming_forward(
            self.configs[name],
            inputs=inputs,
            weight=tensors["weight"],
            weight_scale=tensors.get("weight_scale"),
            outputs=out,
            locks=self.locks,
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            top_k=top_k,
            valid_shape_m=valid_rows,
            compute_config=self.compute_config,
            tuning_config=self.tuning_strs[name],
        )


class LokalN1MoE(nn.Module):
    """Router over the original 128 ids, P (3-bit) and E (2-bit) experts."""

    def __init__(self, config, num_p: int, num_e: int) -> None:
        super().__init__()
        assert config.n_shared_experts == 0
        self.topk = config.num_experts_per_tok
        self.route_scale = config.route_scale
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        self.num_experts = config.n_routed_experts
        self.num_p, self.num_e = num_p, num_e
        hidden, inter = config.hidden_size, config.intermediate_size
        self.shapes = ((2 * inter, hidden), (hidden, inter))
        self.register_buffer(
            "router", torch.empty(self.num_experts, hidden, dtype=torch.bfloat16), False
        )
        self.register_buffer(
            "router_bias", torch.empty(self.num_experts, dtype=torch.float32), False
        )
        self.register_buffer(
            "expert_bounds",
            torch.tensor([0, self.num_experts], dtype=torch.int32),
            False,
        )
        self.stored: dict[str, torch.Tensor] = {}
        self.p: _Part | None = None
        self.e: _Part | None = None

    def take(self, name: str, tensor: torch.Tensor) -> None:
        """A file tensor of this layer (`p.w13.codes`, `e_ids`, `gate.bias`...)."""
        self.stored[name] = tensor.to(self.router.device)

    def process_weights_after_loading(self) -> None:
        t = self.stored
        p_ids, e_ids = t.pop("p_ids").long(), t.pop("e_ids").long()
        assert (len(p_ids), len(e_ids)) == (self.num_p, self.num_e)
        self.router.zero_()
        self.router[p_ids] = t.pop("p.router").to(torch.bfloat16)
        self.router[e_ids] = t.pop("e.router").to(torch.bfloat16)
        bias = t.pop("gate.bias").float()
        self.router_bias.fill_(MISSING_BIAS)
        self.router_bias[p_ids] = bias[p_ids]
        self.router_bias[e_ids] = bias[e_ids]
        self.p = _Part(t, "p", 3, self.shapes)
        self.e = _Part(t, "e", 2, self.shapes)
        assert not t, sorted(t)
        dev = self.router.device
        minus = torch.full((1,), -1, dtype=torch.int32, device=dev)
        maps = []
        for ids in (p_ids, e_ids):
            m = torch.full((self.num_experts,), -1, dtype=torch.int32, device=dev)
            m[ids] = torch.arange(len(ids), dtype=torch.int32, device=dev)
            maps.append(m)
        self.p_map, self.e_map = maps
        # index -1 (no expert) reads the last entry
        self.p_ext, self.e_ext = (torch.cat((m, minus)) for m in maps)
        self.ne = triton.next_power_of_2(max(self.num_p, self.num_e))
        torch.cuda.empty_cache()

    def _group(self, ids: torch.Tensor, rows: int, m: int):
        """Both parts' row grouping in one launch."""
        dev = ids.device
        size = -(-min(rows * m, rows + self.ne * (m - 1)) // m) * m
        sorted_ids = torch.full((2, size), rows, dtype=torch.int32, device=dev)
        expert_ids = torch.empty((2, size // m), dtype=torch.int32, device=dev)
        num = torch.empty(2, dtype=torch.int32, device=dev)
        _group_kernel[(1,)](
            ids,
            self.p_map,
            self.e_map,
            sorted_ids,
            expert_ids,
            num,
            rows,
            RP=triton.next_power_of_2(rows),
            NE=self.ne,
            M=m,
            S=size,
            B=size // m,
            num_warps=4 if rows <= 64 else 8,
        )
        return tuple((sorted_ids[i], expert_ids[i], num[i : i + 1]) for i in range(2))

    def _experts(self, x, ids, weights, src2dst):
        tokens, topk = ids.shape
        rows = tokens * topk
        parts = (self.p, self.e)
        kept = self.num_p + self.num_e
        valid = [max(1, rows * p.num_experts // kept) for p in parts]
        sizes = [
            {n: p.block_m(n, v) for n in ("w13", "w2")} for p, v in zip(parts, valid)
        ]
        distinct = {s for d in sizes for s in d.values()}
        if rows <= FAST_ROWS and len(distinct) == 1:
            both = self._group(ids, rows, distinct.pop())
            aligned = [{n: both[i] for n in ("w13", "w2")} for i in range(2)]
        else:
            aligned = []
            for p, table, d in zip(parts, (self.p_ext, self.e_ext), sizes):
                local = table[ids]
                made = {
                    s: moe_align_block_size(
                        local, s, p.num_experts, ignore_invalid_experts=True
                    )[:3]
                    for s in set(d.values())
                }
                aligned.append({n: made[d[n]] for n in d})
        gate_up = torch.empty(
            (rows, self.shapes[0][0]), dtype=torch.bfloat16, device=x.device
        )
        for p, a, v in zip(parts, aligned, valid):
            p.gemm_into("w13", x, gate_up, a["w13"], topk, v)
        activated = swiglu(gate_up, weights, src2dst, self.gate_cap, self.up_cap)
        del gate_up
        down = torch.empty(
            (rows, self.shapes[1][0]), dtype=torch.bfloat16, device=x.device
        )
        for p, a, v in zip(parts, aligned, valid):
            p.gemm_into("w2", activated, down, a["w2"], 1, v)
        return down

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        """bf16 `[T, H]` -> bf16 `[T, H]`."""
        x = x.contiguous()
        ids, weights, src2dst = select_experts(
            x,
            self.router,
            self.router_bias,
            self.topk,
            self.route_scale,
            self.expert_bounds,
            None,
        )
        down = self._experts(x, ids, weights, src2dst)
        return combine(down, src2dst, self.topk, x.dtype)
