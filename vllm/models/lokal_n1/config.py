# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""lokal-n1 configs: the Inkling 2 loop architecture with fewer experts per layer."""

from typing import Any, ClassVar

from transformers.configuration_utils import PreTrainedConfig

from vllm.models.inkling2.configs import Inkling2ModelConfig

LOKAL_N1_ARCHITECTURE = "LokalN1ForConditionalGeneration"


class LokalN1TextConfig(Inkling2ModelConfig):
    """`experts[layer] = [p, e]`: the layer's two groups of experts, 3-bit and
    2-bit (`expert_format` "lean"), NVFP4 and binary low-rank ("p4lb"), or
    3-bit and binary low-rank ("p3lb")."""

    model_type = "lokal_n1_text"

    def __init__(
        self,
        *,
        experts: list[list[int]] | None = None,
        expert_format: str = "lean",
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if expert_format not in ("lean", "p4lb", "p3lb"):
            raise ValueError(f"unknown expert_format {expert_format!r}")
        self.experts = experts
        self.expert_format = expert_format
        if experts is not None and len(experts) != self.num_hidden_layers:
            raise ValueError("experts needs one [p, e] pair per layer")


class LokalN1Config(PreTrainedConfig):
    model_type = "lokal_n1"
    has_no_defaults_at_init = True
    sub_configs: ClassVar[dict[str, type[PreTrainedConfig]]] = {
        "text_config": LokalN1TextConfig,
    }

    def __init__(
        self,
        *,
        text_config: dict[str, Any] | LokalN1TextConfig | None = None,
        vision_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.text_config = (
            text_config
            if isinstance(text_config, LokalN1TextConfig)
            else LokalN1TextConfig(**(text_config or {}))
        )
        if self.text_config.loop_config is None:
            raise ValueError("lokal-n1 checkpoints have a loop_config")
        self.vision_config = vision_config
        kwargs.setdefault("head_dtype", "float32")
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)

    def get_text_config(self, *args: Any, **kwargs: Any) -> LokalN1TextConfig:
        return self.text_config
