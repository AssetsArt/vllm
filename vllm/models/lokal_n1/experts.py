# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""lokal-n1 experts.

Format `lean` (`expert_format` absent): per layer, `p` experts in 3 bits and
`e` in 2 bits. File tensors per layer `L` (`lean.layers.L.`): `{p,e}_ids` (the
experts' ids among the original 128), `{p,e}.router` (their router rows), and
`{p,e}.{w13,w2}.{codes,scale}`: bit-packed codes (first value in the lowest
bits), value = (code - 2^(bits-1)) * scale, one bf16 scale per 64 values of a
row; `w13` rows are the gate rows, then the up rows. The router keeps the
original 128 ids; the missing experts get a bias of -1e4.

Format `p4lb`: every expert is kept. `p_ids`, `p.router` and
`p4.{w13,w2}.{codes,scale,factor}`: NVFP4 experts as Inkling 2 stores them
(`w13` rows alternate gate and up). `lb_ids`, `lb.router` and
`lb.{w13,w2}.{u,v,h,g,l}`: binary low-rank experts with two paths `p` of rank
`r`, `y = sum_p h_p * (U_p @ (l_p * (V_p^T @ (g_p * x))))` with
`U_p, V_p` in {-1, +1}: `v` `[n, 2r, K / 8]` and `u` `[n, N, 2r / 8]` are bit
rows (bit `i` of byte `j` is column `8j + i`, 1 = +1), path `p` = rank
columns `[p r, (p + 1) r)`; `h` `[n, 2, N]`, `g` `[n, 2, K]`, `l` `[n, 2, r]`;
`w13` rows are the gate rows, then the up rows.

Format `p3lb`: as `p4lb`, with the `p` experts in 3 bits as in `lean`
(`p.{w13,w2}.{codes,scale}`).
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


def _compute_config() -> str:
    from vllm.utils.humming import GemmType

    return json.dumps(
        {
            "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
            "use_f16_accum": False,
            "gemm_type": GemmType.INDEXED.value,
        }
    )


def _tuning(config) -> list:
    from vllm.utils.humming import GemmType, get_heuristics_config

    tuning = get_heuristics_config(
        layer_config=config,
        use_f16_accum=False,
        use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
        gemm_type=GemmType.INDEXED,
    )
    for _, _, kernel_config in tuning:
        # Stream-K's bf16 atomics change the result from run to run.
        kernel_config["use_stream_k"] = False
    return tuning


class _Gemm:
    """The stacked matrices `[E, N, K]` of one projection on Humming's indexed
    (MoE) kernel; rows of the input go to their expert's matrix."""

    def __init__(self, schema, tensors, n: int, k: int, num_experts: int, device):
        from vllm.utils.humming import (
            HummingInputSchema,
            prepare_and_transform_humming_tensors,
        )

        schema, tensors = schema.convert_humming(
            tensors=tensors,
            shape_n_stacks=[n],
            shape_k_stacks=[k],
            param_dtype=torch.bfloat16,
            num_experts=num_experts,
        )
        self.config, self.tensors = prepare_and_transform_humming_tensors(
            tensors=tensors,
            shape_n=n,
            shape_k=k,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            input_schema=HummingInputSchema(),
            weight_schema=schema,
            num_experts=num_experts,
            torch_dtype=torch.bfloat16,
            device=device,
        )
        self.tuning = _tuning(self.config)
        self.tuning_str = json.dumps(self.tuning)
        self.compute_config = _compute_config()
        self.num_experts = num_experts
        self.locks = torch.zeros(2048, dtype=torch.int32, device=device)

    @classmethod
    def uint(cls, codes: torch.Tensor, scale: torch.Tensor, bits: int):
        """Unsigned codes `[E, N, K]` (value = (code - 2^(bits-1)) * scale),
        one bf16 scale per 64 values of a row `[E, N, K / 64]`."""
        from humming.ops import pack_weight
        from humming.schema import HummingWeightSchema

        num, n, k = codes.shape
        packed = torch.cat(
            [
                pack_weight(codes[a : a + 8].to(torch.int32).contiguous(), bits)
                for a in range(0, num, 8)
            ]
        )
        schema = HummingWeightSchema(
            b_dtype=f"uint{bits}", bs_dtype="bfloat16", weight_scale_group_size=64
        )
        tensors = {"weight": packed, "weight_scale": scale.contiguous()}
        return cls(schema, tensors, n, k, num, codes.device)

    @classmethod
    def nvfp4(cls, codes: torch.Tensor, scale: torch.Tensor, factor: torch.Tensor):
        """Inkling 2's NVFP4 experts: `[E, N, K / 2]` bytes, E4M3 scales
        `[E, N, K / 16]`, one factor per expert."""
        from vllm.utils.humming import ModeloptNvfp4WeightSchema

        num, n, k = codes.shape[0], codes.shape[1], codes.shape[2] * 2
        if tuple(scale.shape) != (num, n, k // 16) or tuple(factor.shape) != (num,):
            raise ValueError("p4: unexpected NVFP4 tensor shapes")
        tensors = {
            "weight": codes.contiguous(),
            "weight_scale": scale.view(torch.float8_e4m3fn).contiguous(),
            "weight_scale_2": factor.float().contiguous(),
        }
        return cls(ModeloptNvfp4WeightSchema(), tensors, n, k, num, codes.device)

    def block_m(self, rows: int) -> int:
        for lower, upper, config in self.tuning:
            if lower < rows <= upper:
                return config["block_shape"][0]
        return 64

    def gemm_into(self, inputs, out, alignment, top_k, valid_rows):
        """Writes the rows of `out` whose expert is in this projection."""
        from vllm.utils.humming import humming_forward

        sorted_ids, expert_ids, num_tokens_padded = alignment
        extra = {}
        if "weight_scale_2" in self.tensors:
            extra["weight_scale_2"] = self.tensors["weight_scale_2"]
        return humming_forward(
            self.config,
            inputs=inputs,
            weight=self.tensors["weight"],
            weight_scale=self.tensors.get("weight_scale"),
            outputs=out,
            locks=self.locks,
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            top_k=top_k,
            valid_shape_m=valid_rows,
            compute_config=self.compute_config,
            tuning_config=self.tuning_str,
            **extra,
        )


class _Part:
    """One group of experts of a layer, all at the same bit width."""

    def __init__(self, stored: dict[str, torch.Tensor], part: str, bits: int, shapes):
        self.gemms = {}
        for name in ("w13", "w2"):
            codes = stored.pop(f"{part}.{name}.codes")
            scale = stored.pop(f"{part}.{name}.scale")
            chunks = []
            for a in range(0, codes.shape[0], 8):
                c = _unpack(codes[a : a + 8], bits)
                chunks.append(_interleave(c) if name == "w13" else c)
            if name == "w13":
                scale = _interleave(scale)
            del codes
            self.gemms[name] = _Gemm.uint(torch.cat(chunks), scale, bits)
        self.num_experts = self.gemms["w13"].num_experts

    def block_m(self, name: str, rows: int) -> int:
        return self.gemms[name].block_m(rows)

    def gemm_into(self, name, inputs, out, alignment, top_k, valid_rows):
        return self.gemms[name].gemm_into(inputs, out, alignment, top_k, valid_rows)


class _Nvfp4Part(_Part):
    """The NVFP4 experts (`p4.*`), rows as Inkling 2 stores them."""

    def __init__(self, stored: dict[str, torch.Tensor]):
        self.gemms = {
            name: _Gemm.nvfp4(
                stored.pop(f"p4.{name}.codes"),
                stored.pop(f"p4.{name}.scale"),
                stored.pop(f"p4.{name}.factor"),
            )
            for name in ("w13", "w2")
        }
        self.num_experts = self.gemms["w13"].num_experts


def _signs(bits: torch.Tensor) -> torch.Tensor:
    """Bit rows `[..., B]` -> int8 `[..., 8 B]` in {-1, +1}."""
    shift = torch.arange(8, device=bits.device, dtype=torch.uint8)
    b = (bits.unsqueeze(-1) >> shift) & 1
    return (b.to(torch.int8) * 2 - 1).flatten(-2)


@triton.jit
def _path_scale_kernel(
    X, Ids, G, Out, TOPK: tl.constexpr, K: tl.constexpr, B: tl.constexpr
):
    """`Out[2 row + p] = X[row / TOPK] * G[e, p]` for the rows of a low-rank
    expert `e = Ids[row]` (zero for the other rows)."""
    row = tl.program_id(0)
    path = tl.program_id(1)
    offs = tl.program_id(2) * B + tl.arange(0, B)
    inside = offs < K
    e = tl.load(Ids + row)
    use = e >= 0
    x = tl.load(X + (row // TOPK) * K + offs, mask=inside & use, other=0.0)
    g = tl.load(
        G + (tl.where(use, e, 0) * 2 + path) * K + offs, mask=inside & use, other=0.0
    )
    y = x.to(tl.float32) * g.to(tl.float32)
    tl.store(Out + (row * 2 + path) * K + offs, y.to(tl.bfloat16), mask=inside)


class _LowRankPart:
    """The binary low-rank experts (`lb.*`). Each projection is two indexed
    GEMMs with signs as 2-bit codes (1, 3 -> -1, +1): `V^T` per (expert, path)
    with the rank scale `l` as its row scale, then `U` per expert with `h_p`
    as the scale of path `p`'s columns; the column scale `g` is applied to the
    inputs first."""

    def __init__(self, stored: dict[str, torch.Tensor], shapes):
        self.first, self.second, self.g, self.rank = {}, {}, {}, {}
        for name, (n, k) in zip(("w13", "w2"), shapes):
            u, v = stored.pop(f"lb.{name}.u"), stored.pop(f"lb.{name}.v")
            h, g, l_ = (stored.pop(f"lb.{name}.{x}") for x in ("h", "g", "l"))
            num, r = v.shape[0], v.shape[1] // 2
            shapes_ok = (
                r % 64 == 0
                and tuple(v.shape) == (num, 2 * r, k // 8)
                and tuple(u.shape) == (num, n, 2 * r // 8)
                and tuple(h.shape) == (num, 2, n)
                and tuple(g.shape) == (num, 2, k)
                and tuple(l_.shape) == (num, 2, r)
            )
            if not shapes_ok:
                raise ValueError(f"lb.{name}: unexpected low-rank tensor shapes")
            codes = torch.cat([_signs(v[a : a + 8]) + 2 for a in range(0, num, 8)])
            scale = l_.reshape(num * 2, r, 1).expand(-1, -1, k // 64).to(torch.bfloat16)
            self.first[name] = _Gemm.uint(codes.view(num * 2, r, k), scale, 2)
            del codes
            codes = torch.cat([_signs(u[a : a + 8]) + 2 for a in range(0, num, 8)])
            scale = h.transpose(1, 2).repeat_interleave(r // 64, dim=2)
            if name == "w13":
                codes, scale = _interleave(codes), _interleave(scale)
            self.second[name] = _Gemm.uint(codes, scale.to(torch.bfloat16), 2)
            del codes
            self.g[name] = g.to(torch.bfloat16).contiguous()
            self.rank[name] = r
        self.num_experts = num

    def gemm_into(self, name, inputs, out, local, top_k, aligns):
        """Writes the rows of `out` whose expert is low-rank; `local` `[rows]`
        holds each row's low-rank expert (-1: another part's); `aligns` gives
        the row groupings of `local` ("lb") and of its (expert, path) rows
        ("pair")."""
        rows, k = local.numel(), inputs.shape[1]
        scaled = torch.empty((rows * 2, k), dtype=torch.bfloat16, device=inputs.device)
        block = 256
        _path_scale_kernel[(rows, 2, triton.cdiv(k, block))](
            inputs, local, self.g[name], scaled, TOPK=top_k, K=k, B=block
        )
        first, second = self.first[name], self.second[name]
        r = self.rank[name]
        inner = torch.empty((rows * 2, r), dtype=torch.bfloat16, device=inputs.device)
        align = aligns.get("pair", first.block_m(rows * 2))
        first.gemm_into(scaled, inner, align, 1, rows * 2)
        del scaled
        align = aligns.get("lb", second.block_m(rows))
        second.gemm_into(inner.view(rows, 2 * r), out, align, 1, rows)


class _Aligns:
    """Row groupings by expert (`moe_align_block_size`), made once per
    (source, block size) and shared by the projections of a forward pass."""

    def __init__(self, **sources: tuple[torch.Tensor, int]):
        self.sources = sources
        self.made: dict = {}

    def get(self, name: str, m: int):
        if (name, m) not in self.made:
            ids, num_experts = self.sources[name]
            self.made[name, m] = moe_align_block_size(
                ids, m, num_experts, ignore_invalid_experts=True
            )[:3]
        return self.made[name, m]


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
        self.lb: _LowRankPart | None = None
        expert_format = getattr(config, "expert_format", "lean")
        self.low_rank = expert_format in ("p4lb", "p3lb")
        self.p3 = expert_format == "p3lb"

    def take(self, name: str, tensor: torch.Tensor) -> None:
        """A file tensor of this layer (`p.w13.codes`, `e_ids`, `gate.bias`...)."""
        self.stored[name] = tensor.to(self.router.device)

    def process_weights_after_loading(self) -> None:
        if self.low_rank:
            return self._load_low_rank()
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

    def _load_low_rank(self) -> None:
        t = self.stored
        p_ids, lb_ids = t.pop("p_ids").long(), t.pop("lb_ids").long()
        every = torch.cat((p_ids, lb_ids)).sort().values.cpu()
        if (len(p_ids), len(lb_ids)) != (self.num_p, self.num_e) or not torch.equal(
            every, torch.arange(self.num_experts)
        ):
            raise ValueError("low-rank layers need p_ids and lb_ids covering every expert")
        self.router[p_ids] = t.pop("p.router").to(torch.bfloat16)
        self.router[lb_ids] = t.pop("lb.router").to(torch.bfloat16)
        self.router_bias.copy_(t.pop("gate.bias").float())
        if self.p3:
            for name, (n, k) in zip(("w13", "w2"), self.shapes):
                if tuple(t[f"p.{name}.codes"].shape) != (self.num_p, n, k * 3 // 8):
                    raise ValueError(f"p.{name}: unexpected 3-bit tensor shapes")
            self.p = _Part(t, "p", 3, self.shapes)
        else:
            for name, (n, k) in zip(("w13", "w2"), self.shapes):
                codes = t[f"p4.{name}.codes"]
                if tuple(codes.shape) != (self.num_p, n, k // 2):
                    raise ValueError(f"p4.{name}: unexpected NVFP4 tensor shapes")
            self.p = _Nvfp4Part(t)
        self.lb = _LowRankPart(t, self.shapes)
        if self.lb.num_experts != self.num_e:
            raise ValueError("lb tensors do not hold one expert per lb_ids entry")
        assert not t, sorted(t)
        dev = self.router.device
        minus = torch.full((1,), -1, dtype=torch.int32, device=dev)
        maps = []
        for ids in (p_ids, lb_ids):
            m = torch.full((self.num_experts,), -1, dtype=torch.int32, device=dev)
            m[ids] = torch.arange(len(ids), dtype=torch.int32, device=dev)
            maps.append(torch.cat((m, minus)))
        self.p_ext, self.lb_ext = maps
        torch.cuda.empty_cache()

    def _experts_low_rank(self, x, ids, weights, src2dst):
        tokens, topk = ids.shape
        rows = tokens * topk
        local_lb = self.lb_ext[ids].reshape(-1)
        paths = torch.arange(2, device=ids.device, dtype=local_lb.dtype)
        pair = torch.where(local_lb[:, None] >= 0, local_lb[:, None] * 2 + paths, -1)
        aligns = _Aligns(
            p=(self.p_ext[ids], self.p.num_experts),
            lb=(local_lb.reshape(-1, 1), self.num_e),
            pair=(pair.reshape(-1, 1), 2 * self.num_e),
        )
        gate_up = torch.empty(
            (rows, self.shapes[0][0]), dtype=torch.bfloat16, device=x.device
        )
        self.p.gemm_into(
            "w13", x, gate_up, aligns.get("p", self.p.block_m("w13", rows)), topk, rows
        )
        self.lb.gemm_into("w13", x, gate_up, local_lb, topk, aligns)
        activated = swiglu(gate_up, weights, src2dst, self.gate_cap, self.up_cap)
        del gate_up
        down = torch.empty(
            (rows, self.shapes[1][0]), dtype=torch.bfloat16, device=x.device
        )
        self.p.gemm_into(
            "w2", activated, down, aligns.get("p", self.p.block_m("w2", rows)), 1, rows
        )
        self.lb.gemm_into("w2", activated, down, local_lb, 1, aligns)
        return down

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
        experts = self._experts_low_rank if self.low_rank else self._experts
        down = experts(x, ids, weights, src2dst)
        return combine(down, src2dst, self.topk, x.dtype)
