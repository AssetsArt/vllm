# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""lokal-n1: a compressed derivative of Inkling 2 Mini (one GPU).

The Inkling 2 loop architecture and kernels, with per layer `p` experts in
3 bits and `e` in 2 bits (`experts.py`), and the attention projections, token
tables and vision encoder linears in 4 bits (`quant.py`).
"""

from collections.abc import Iterable

import regex as re
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState
from vllm.models.inkling2.nvidia.attention import Inkling2Attention
from vllm.models.inkling2.nvidia.loop import (
    LOOP_STREAMS,
    Inkling2LoopDecoderLayer,
    Inkling2LoopModel,
    Inkling2MessageController,
)
from vllm.models.inkling2.nvidia.model import (
    Inkling2AttnRes,
    Inkling2ForConditionalGeneration,
    Inkling2RMSNorm,
)
from vllm.models.inkling2.nvidia.sconv import (
    ATTN_STREAM,
    MLP_STREAM,
    Inkling2ShortConv,
)
from vllm.models.inkling2.nvidia.vision import Inkling2VisionEncoder

from .config import LokalN1Config, LokalN1TextConfig
from .experts import LokalN1MoE
from .quant import Dense4, Embed4, Head4, nibbles, quantize4

_ATTN_4BIT = ("wq_du", "wr_du", "gate_attn", "wk_dv", "wv_dv", "wo_ud")


def _expand4(pair: dict[str, torch.Tensor]) -> torch.Tensor:
    """A 4-bit matrix of the file as bf16."""
    codes = nibbles(pair["codes4"]).float() - 8
    scale = pair["scale"].float()
    return (
        (codes.view(*scale.shape, -1) * scale.unsqueeze(-1))
        .view(codes.shape)
        .to(torch.bfloat16)
    )


def _vision_4bit(visual: nn.Module, stored: dict[str, dict[str, torch.Tensor]]):
    """Runs the vision encoder's linears on their 4-bit matrices (q, k and v
    of a layer stacked); returns the replaced modules' names."""
    device = next(visual.parameters()).device
    replaced = []
    for name, module in visual.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        keys = (
            [name.removesuffix("qkv_proj") + p for p in ("q_proj", "k_proj", "v_proj")]
            if name.endswith(".qkv_proj")
            else [name]
        )
        if not all(k in stored for k in keys):
            continue
        parts = [stored.pop(k) for k in keys]
        dense = Dense4.from_file(
            [(p["codes4"].to(device), p["scale"].to(device)) for p in parts]
        )
        assert dense.rows == module.out_features, name
        module.forward = _linear4(dense, module.bias)
        module.weight.data = module.weight.data.new_empty((0, module.in_features))
        replaced.append(name)
    assert not stored, sorted(stored)[:5]
    torch.cuda.empty_cache()
    return replaced


def _linear4(dense: Dense4, bias: torch.Tensor | None):
    def forward(x: torch.Tensor) -> torch.Tensor:
        y = dense(x.reshape(-1, x.shape[-1])).view(*x.shape[:-1], -1)
        return y if bias is None else (y.float() + bias.float()).to(x.dtype)

    return forward


class LokalN1Attention(Inkling2Attention):
    """Inkling 2 attention with 4-bit projections: the query side (q, r,
    gate, sink) as one matrix, k, v and the output projection."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        for linear in (self.qkvr, self.wo_ud):
            linear.weight.data = linear.weight.data.new_empty(
                (0, linear.weight.shape[1])
            )
        self.stored: dict[str, torch.Tensor] = {}
        self.q4 = self.k4 = self.v4 = self.o4 = None

    def take(self, name: str, tensor: torch.Tensor) -> None:
        self.stored[name] = tensor.to(self.q_scale.device)

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        t = self.stored
        sink_codes, sink_scales = quantize4(t.pop("attn_sink_proj"), 32)
        parts = [t.pop(f"{n}.codes4") for n in ("wq_du", "wr_du", "gate_attn")]
        scales = [t.pop(f"{n}.scale") for n in ("wq_du", "wr_du", "gate_attn")]
        assert [p.shape[0] for p in parts] + [sink_codes.shape[0]] == list(
            self.split_sizes[:4]
        )
        self.q4 = Dense4.from_codes(
            torch.cat([*(nibbles(p) for p in parts), sink_codes]),
            torch.cat([*scales, sink_scales]),
        )
        self.k4, self.v4, self.o4 = (
            Dense4.from_file([(t.pop(f"{n}.codes4"), t.pop(f"{n}.scale"))])
            for n in ("wk_dv", "wv_dv", "wo_ud")
        )
        assert not t, sorted(t)
        torch.cuda.empty_cache()

    def _project(
        self, x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor
    ) -> list[torch.Tensor]:
        assert self.q4 is not None and self.k4 is not None and self.v4 is not None
        return [
            *self.q4(x_q).split(self.split_sizes[:4], dim=-1),
            self.k4(x_k),
            self.v4(x_v),
        ]

    def forward(
        self,
        positions: torch.Tensor,
        x_q: torch.Tensor,
        x_k: torch.Tensor | None = None,
        x_v: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        if self.is_local and x_k is None:
            x_k = x_v = x_q
        assert x_k is not None and x_v is not None and self.o4 is not None
        q, r, gate, sinks, k, v = self._project(x_q, x_k, x_v)
        output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
        self._attention(
            positions,
            q,
            r,
            gate,
            sinks,
            k,
            v,
            self.k_sconv.dynamic_taps(x_k),
            self.v_sconv.dynamic_taps(x_v),
            tau,
            output,
            pass_idx,
        )
        return self.o4(output, out)


class LokalN1DecoderLayer(Inkling2LoopDecoderLayer):
    """A decoder layer; loop core layers (`num_passes > 1`) also have the
    message controllers and per-pass caches."""

    def __init__(
        self,
        config: LokalN1TextConfig,
        layer_id: int,
        prefix: str,
        num_passes: int,
        num_p: int,
        num_e: int,
    ) -> None:
        nn.Module.__init__(self)
        self.is_local = layer_id in config.local_layer_ids
        num_kv_heads = (
            config.swa_num_key_value_heads
            if self.is_local
            else config.num_key_value_heads
        )
        self.conv_states = tuple(
            InklingConvState(
                num_kv_heads=num_kv_heads,
                head_dim=config.swa_head_dim if self.is_local else config.head_dim,
                hidden_size=config.hidden_size,
                kernel_size=config.sconv_kernel_size,
                prefix=f"{prefix}.conv_state" + (f".pass{p}" if p else ""),
                replicate_hidden=True,
            )
            for p in range(num_passes)
        )
        self.conv_state = self.conv_states[0]
        self.attn = LokalN1Attention(
            config,
            self.is_local,
            self.conv_state,
            prefix=f"{prefix}.attn",
            pass_conv_states=self.conv_states[1:],
        )
        eps = config.rms_norm_eps
        self.num_attn_inputs = 1 if self.is_local else 3
        self.attn_norm = Inkling2RMSNorm(
            config.hidden_size, eps, num_inputs=self.num_attn_inputs
        )
        self.mlp_norm = Inkling2RMSNorm(config.hidden_size, eps)
        self.mlp = LokalN1MoE(config, num_p, num_e)
        self.attn_sconv, self.mlp_sconv = (
            Inkling2ShortConv(
                config.hidden_size, config.sconv_kernel_size, self.conv_state, stream
            )
            for stream in (ATTN_STREAM, MLP_STREAM)
        )
        self.looped = num_passes > 1
        if not self.looped:
            return
        rank, width = config.loop_config["gate_rank"], config.hidden_size
        streams = len(LOOP_STREAMS)
        self.register_buffer(
            "controller_down",
            torch.empty(streams, rank, 2 * width, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "controller_gain_forget",
            torch.empty(streams, 2 * width, rank, dtype=torch.bfloat16),
            persistent=False,
        )
        self.controllers = nn.ModuleDict(
            {
                stream: Inkling2MessageController(
                    self.controller_down[i],
                    self.controller_gain_forget[i, :width],
                    self.controller_gain_forget[i, width:],
                )
                for i, stream in enumerate(LOOP_STREAMS)
            }
        )

    def process_weights_after_loading(self) -> None:
        if self.looped:
            super().process_weights_after_loading()


class _DraftInputEmbedding(nn.Module):
    """The target's input embedding (the 4-bit token table, then `embed_norm`) for
    a drafter that shares it, as `draft_input_embedding`: the drafter's inputs are
    embedded as the target's own. Holds no parameters of its own."""

    def __init__(self, model: "LokalN1Model") -> None:
        super().__init__()
        object.__setattr__(self, "_model", model)  # a reference, not a submodule

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._model.embed_input_ids(input_ids)


class LokalN1Model(Inkling2LoopModel):
    """The Inkling 2 loop model with lokal-n1 layers and a 4-bit input table."""

    def __init__(self, config: LokalN1TextConfig, prefix: str) -> None:
        nn.Module.__init__(self)
        config.check_loop_options()
        assert config.experts is not None, "config.json needs `experts`"
        self.config = config
        self.block_size = config.n_layers_per_attn_res_block
        self.normalize_values = config.attn_res_normalize_values
        self.embed_tokens = Embed4()
        self.embed_norm = Inkling2RMSNorm(
            config.hidden_size, config.rms_norm_eps, out_dtype=None
        )
        core = config.loop_core_layers
        self.layers = nn.ModuleList(
            LokalN1DecoderLayer(
                config,
                i,
                f"{prefix}.layers.{i}",
                config.num_loop_passes if i in core else 1,
                *config.experts[i],
            )
            for i in range(config.num_hidden_layers)
        )
        self.attn_res = Inkling2AttnRes(config)
        self.norm = Inkling2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.allreduce_workspace = None
        self.seq_parallel = None
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self.loop_core = core
        self.hidden_size = config.hidden_size
        shape = (2 * len(core), config.hidden_size)
        self.middle_cycle_cross_pass_queries = nn.Parameter(
            torch.zeros(shape, dtype=torch.float32), requires_grad=False
        )
        self.middle_cycle_cross_pass_kv_queries = nn.Parameter(
            torch.zeros(shape, dtype=torch.float32), requires_grad=False
        )
        self.register_buffer(
            "message_queries",
            torch.zeros(
                len(core), len(LOOP_STREAMS), config.hidden_size, dtype=torch.float32
            ),
            persistent=False,
        )
        self.draft_input_embedding = _DraftInputEmbedding(self)


class LokalN1LogitsProcessor(LogitsProcessor):
    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        assert embedding_bias is None
        return lm_head(hidden_states)


class LokalN1ForConditionalGeneration(Inkling2ForConditionalGeneration):
    """Text and images; the image path (processor, vision encoder, encoder
    CUDA graphs) is Inkling 2's, with the encoder's linears in 4 bits."""

    supports_lora = False
    # DFlash drafts (incoai/Inkling-2-Mini-DFlash2) give their target_layer_ids as
    # layer visits, the last one the final-norm output, as the loop numbers its
    # aux hidden states: they are used without vLLM's usual +1.
    dflash_target_layer_ids_as_is = True
    _renames = (
        ("model.llm.", "model."),
        (".q_l2_clip.scale", ".q_scale"),
        (".rel_l2_clip.scale", ".r_scale"),
        (".rel_logits_proj.proj", ".rel_logits_proj"),
    )
    _norm_shards = {".q_input_norm.": 0, ".k_input_norm.": 1, ".v_input_norm.": 2}

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config: LokalN1Config = vllm_config.model_config.hf_config
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("lokal-n1 runs on one GPU (tensor_parallel_size=1)")
        assert vllm_config.parallel_config.pipeline_parallel_size == 1
        if vllm_config.model_config.enable_prompt_embeds:
            raise ValueError("lokal-n1 does not support prompt embeddings")
        if vllm_config.lora_config is not None:
            raise ValueError("lokal-n1 does not support LoRA")
        self.config = config
        self.text_config = text_config = config.text_config
        mm = vllm_config.model_config.multimodal_config
        self.visual = (
            Inkling2VisionEncoder(config.vision_config, text_config.hidden_size)
            if config.vision_config is not None
            and mm is not None
            and mm.get_limit_per_prompt("image")
            else None
        )
        self.model = LokalN1Model(text_config, f"{prefix}model")
        self.lm_head = Head4()
        self.logits_processor = LokalN1LogitsProcessor(
            text_config.padded_vocab_size,
            org_vocab_size=text_config.vocab_size,
            soft_cap=text_config.final_logit_softcapping,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        layers = self.model.layers
        loaded: set[str] = set()
        trained_queries: dict[str, torch.Tensor] = {}
        official_queries: dict[str, torch.Tensor] = {}
        tables: dict[str, torch.Tensor] = {}
        sconv_halves: dict[str, dict[str, torch.Tensor]] = {}
        visual: list[tuple[str, torch.Tensor]] = []
        visual4: dict[str, dict[str, torch.Tensor]] = {}
        for name, weight in weights:
            if name.startswith("model.visual."):
                if self.visual is None:
                    continue
                name = name.removeprefix("model.visual.")
                m = re.fullmatch(r"(.+?)(\.weight)?\.(codes4|scale)", name)
                if m is None:
                    visual.append((name, weight))
                    continue
                pair = visual4.setdefault(m.group(1), {})
                pair[m.group(3)] = weight
                if m.group(2) is None and len(pair) == 2:
                    # The position table: expanded to bf16.
                    visual.append((m.group(1), _expand4(visual4.pop(m.group(1)))))
                continue
            if name.startswith("lean.layers."):
                _, _, layer, rest = name.split(".", 3)
                layers[int(layer)].mlp.take(rest, weight)
                continue
            if name.startswith("lean.norm."):
                trained_queries[name.removeprefix("lean.norm.")] = weight
                continue
            if ".attn_res." in name:
                official_queries[name] = weight
                continue
            m = re.fullmatch(r"model\.llm\.layers\.(\d+)\.(.+)", name)
            if m is not None:
                layer, rest = layers[int(m.group(1))], m.group(2)
                if rest == "mlp.gate.bias":
                    layer.mlp.take("gate.bias", weight)
                    continue
                attn = re.fullmatch(r"attn\.(\w+)\.weight(\.codes4|\.scale|)", rest)
                if attn is not None and (
                    attn.group(1) in _ATTN_4BIT or attn.group(1) == "attn_sink_proj"
                ):
                    key = attn.group(1) + (attn.group(2) or "")
                    layer.attn.take(key, weight)
                    continue
                if rest.endswith(("weight_proj.codes4", "weight_proj.scale")):
                    base, kind = name.rsplit(".", 1)
                    sconv_halves.setdefault(base, {})[kind] = weight
                    if len(sconv_halves[base]) < 2:
                        continue
                    weight, name = _expand4(sconv_halves.pop(base)), base
            if name.startswith(("model.llm.embed.weight.", "model.llm.unembed.weight.")):
                tables[name] = weight
                continue
            loaded.add(self._load(params, name, weight))
        assert not sconv_halves, sorted(sconv_halves)
        loaded |= self._load_queries(params, trained_queries, official_queries)
        dev = self.model.norm.weight.device
        self.model.embed_tokens.set(
            tables.pop("model.llm.embed.weight.codes4").to(dev),
            tables.pop("model.llm.embed.weight.scale").to(dev),
        )
        self.lm_head.set(
            tables.pop("model.llm.unembed.weight.codes4").to(dev),
            tables.pop("model.llm.unembed.weight.scale").to(dev),
        )
        assert not tables, sorted(tables)
        stored = {"qkvr", "wo_ud"}
        provided = {n for n in params if n.split(".")[-2] in stored}
        if self.visual is not None:
            loaded |= {f"visual.{n}" for n in self.visual.load_weights(visual)}
            provided |= {f"visual.{n}.weight" for n in _vision_4bit(self.visual, visual4)}
        if missing := params.keys() - loaded - provided:
            raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
        return loaded | provided

    def _load(self, params, name: str, weight: torch.Tensor) -> str:
        for old, new in self._renames:
            name = name.replace(old, new)
        shard = None
        for old, index in self._norm_shards.items():
            if old in name:
                name, shard = name.replace(old, ".attn_norm."), index
        if name not in params:
            raise ValueError(f"Unexpected checkpoint tensor: {name}")
        param = params[name]
        loader = getattr(param, "weight_loader", default_weight_loader)
        if shard is None:
            loader(param, weight)
        else:
            loader(param, weight, shard)
        return name

    def _load_queries(self, params, trained, official) -> set[str]:
        """The residual-mix queries: the trained ones of the file replace the
        official ones (`lean.norm.<Hugging Face name>`)."""
        loaded = set()
        for name, weight in official.items():
            key = name.removeprefix("model.llm.attn_res.")
            if (m := re.fullmatch(r"attn_queries\.(\d+)", key)) is not None:
                hf = f"layers.{int(m.group(1)) + 1}.attention_input.query"
            elif (m := re.fullmatch(r"mlp_queries\.(\d+)", key)) is not None:
                hf = f"layers.{m.group(1)}.mlp_input.query"
            else:
                assert key == "output_query", name
                hf = "final_input.query"
            weight = trained.pop(hf, weight)
            loaded.add(self._load(params, name, weight))
        assert not trained, sorted(trained)
        return loaded
