import copy
import math
from typing import Any, Unpack

import torch
from torch import nn
from transformers import (
    ModernBertConfig,
    ModernBertPreTrainedModel,
)
from transformers.masking_utils import (
    create_bidirectional_mask,
    create_bidirectional_sliding_window_mask,
)
from transformers.modeling_outputs import (
    BaseModelOutput,
    MaskedLMOutput,
)
from transformers.models.modernbert.modeling_modernbert import (
    ACT2FN,
    ModernBertEmbeddings,
    ModernBertEncoderLayer,
    ModernBertPredictionHead,
    ModernBertRotaryEmbedding,
)
from transformers.utils import auto_docstring
from transformers.utils.generic import (
    TransformersKwargs,
    can_return_tuple,
    merge_with_config_defaults,
)
from transformers.utils.output_capturing import capture_outputs

from src.logger import custom_logger
from src.models.utils import build_repetition_indices


class ModernBertEmbeddingsFactorized(nn.Module):
    def __init__(self, config: ModernBertConfig, embedding_size: int):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(
            config.vocab_size, embedding_size, padding_idx=config.pad_token_id
        )
        self.embedding_projection = nn.Linear(embedding_size, config.hidden_size, bias=False)
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps, bias=config.norm_bias)
        self.drop = nn.Dropout(config.embedding_dropout)

    def forward(
        self, input_ids: torch.LongTensor | None = None, inputs_embeds: torch.Tensor | None = None
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            hidden_states = self.drop(self.norm(inputs_embeds))
        else:
            hidden_states = self.drop(
                self.norm(self.embedding_projection(self.tok_embeddings(input_ids)))
            )
        return hidden_states


class ModernBertPredictionHeadFactorized(nn.Module):
    def __init__(self, config: ModernBertConfig, embedding_size: int):
        super().__init__()
        self.config = config
        self.dense = nn.Linear(config.hidden_size, embedding_size, config.classifier_bias)
        self.act = ACT2FN[config.classifier_activation]
        self.norm = nn.LayerNorm(embedding_size, eps=config.norm_eps, bias=config.norm_bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.norm(self.act(self.dense(hidden_states)))


class ModernBertModel(ModernBertPreTrainedModel):
    def __init__(
        self,
        config: ModernBertConfig,
        repetition_factor,
        repetition_schema="layer_repetition",
        memory_efficient_repetition=False,
    ):
        super().__init__(config)
        self.config = config
        if getattr(config, "force_full_attention", False):
            config.layer_types = ["full_attention"] * config.num_hidden_layers
        embedding_size = getattr(config, "embedding_size", None)
        if embedding_size is not None:
            self.embeddings = ModernBertEmbeddingsFactorized(config, embedding_size)
        else:
            self.embeddings = ModernBertEmbeddings(config)
        self.repetition_factor = repetition_factor
        self.repetition_schema = repetition_schema
        self.memory_efficient_repetition = memory_efficient_repetition

        repetition_indices = build_repetition_indices(
            config.num_hidden_layers, repetition_factor, repetition_schema
        )

        if memory_efficient_repetition:
            self.layers: nn.ModuleList = nn.ModuleList(
                [
                    ModernBertEncoderLayer(config, layer_idx)
                    for layer_idx in range(config.num_hidden_layers)
                ]
            )
            self._repetition_indices = repetition_indices
            self._repetition_groups: dict[int, list[int]] = {}
        else:
            first_occurrence: dict[int, int] = {}
            self._repetition_groups = {}
            self.layers: nn.ModuleList = nn.ModuleList()
            for pos, base_idx in enumerate(repetition_indices):
                self._repetition_groups.setdefault(base_idx, []).append(pos)
                if base_idx not in first_occurrence:
                    self.layers.append(ModernBertEncoderLayer(config, base_idx))
                    first_occurrence[base_idx] = pos
                else:
                    self.layers.append(copy.deepcopy(self.layers[first_occurrence[base_idx]]))

        self.final_norm = nn.LayerNorm(
            config.hidden_size, eps=config.norm_eps, bias=config.norm_bias
        )
        self.rotary_emb = ModernBertRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()
        self.sync_repetition_weights()

    def get_input_embeddings(self):
        return self.embeddings.tok_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.tok_embeddings = value

    def set_repetition_factor(self, factor: int | str, schema: str | None = None) -> None:
        if not self.memory_efficient_repetition:
            raise RuntimeError(
                "set_repetition_factor can only be used with memory_efficient_repetition=True. "
                "With materialized repetition, layers are copied at init time and cannot be "
                "dynamically resized."
            )
        self.repetition_factor = factor
        if schema is not None:
            self.repetition_schema = schema
        self._repetition_indices = build_repetition_indices(
            self.config.num_hidden_layers, self.repetition_factor, self.repetition_schema
        )

    def sync_repetition_gradients(self) -> None:
        for _, member_indices in self._repetition_groups.items():
            params_per_pos = [dict(self.layers[i].named_parameters()) for i in member_indices]
            for name in params_per_pos[0]:
                if "lora_" in name:
                    continue
                trainable = [
                    p
                    for p in (params_per_pos[i][name] for i in range(len(member_indices)))
                    if p.requires_grad and p.grad is not None
                ]
                if not trainable:
                    continue
                total = sum(p.grad for p in trainable)
                for p in trainable:
                    p.grad.copy_(total)

    def sync_repetition_weights(self) -> None:
        with torch.no_grad():
            for _, member_indices in self._repetition_groups.items():
                ref = member_indices[0]
                for other in member_indices[1:]:
                    for name, ref_param in self.layers[ref].named_parameters():
                        if "lora_" in name:
                            continue
                        other_param = dict(self.layers[other].named_parameters())[name]
                        other_param.data.copy_(ref_param.data)

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutput:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        seq_len = inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1]
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

        hidden_states = self.embeddings(input_ids=input_ids, inputs_embeds=inputs_embeds)

        if not isinstance(attention_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": hidden_states,
                "attention_mask": attention_mask,
            }
            attention_mask_mapping = {
                "full_attention": create_bidirectional_mask(**mask_kwargs),
                "sliding_attention": create_bidirectional_sliding_window_mask(**mask_kwargs),
            }

        position_embeddings = {}
        for layer_type in self.config.layer_types:
            position_embeddings[layer_type] = self.rotary_emb(
                hidden_states, position_ids, layer_type
            )

        if self.memory_efficient_repetition:
            for base_idx in self._repetition_indices:
                encoder_layer = self.layers[base_idx]
                hidden_states = encoder_layer(
                    hidden_states,
                    attention_mask=attention_mask_mapping[encoder_layer.attention_type],
                    position_embeddings=position_embeddings[encoder_layer.attention_type],
                    **kwargs,
                )
        else:
            for encoder_layer in self.layers:
                hidden_states = encoder_layer(
                    hidden_states,
                    attention_mask=attention_mask_mapping[encoder_layer.attention_type],
                    position_embeddings=position_embeddings[encoder_layer.attention_type],
                    **kwargs,
                )

        hidden_states = self.final_norm(hidden_states)

        return BaseModelOutput(last_hidden_state=hidden_states)


class ModernBertConfigCustom(ModernBertConfig):
    model_type = "modern_bert"

    def __init__(
        self,
        lora_config: dict[str, Any] | None = None,
        freeze_config: dict[str, Any] | None = None,
        repetition_factor: int = 1,
        repetition_schema: str = "layer_repetition",
        memory_efficient_repetition: bool = False,
        embedding_size: int | None = None,
        auto_map: dict = {},
        **kwargs,
    ):
        rope_parameters = kwargs.get("rope_parameters", {})
        if kwargs.get("force_full_attention", False):
            if rope_parameters != {}:
                kwargs["rope_parameters"] = {
                    k: v
                    for k, v in rope_parameters.items()
                    if k == "full_attention" and isinstance(v, dict)
                }
            else:
                kwargs["rope_parameters"] = {}
                kwargs["rope_parameters"]["full_attention"] = {
                    "rope_theta": 160000.0,
                    "rope_type": "default",
                }

        super().__init__(**kwargs)
        self.lora_config = lora_config or {}
        self.freeze_config = freeze_config or []
        self.repetition_factor = repetition_factor
        self.repetition_schema = repetition_schema
        self.memory_efficient_repetition = memory_efficient_repetition
        self.embedding_size = embedding_size
        self.force_full_attention = kwargs.get("force_full_attention", False)
        self.auto_map = auto_map

    def standardize_rope_params(self) -> None:
        if self.rope_parameters is not None and self.layer_types is not None:
            valid_keys = set(self.layer_types)
            if not set(self.rope_parameters.keys()).issubset(valid_keys):
                self.rope_parameters = {
                    k: v for k, v in self.rope_parameters.items() if k in valid_keys
                }
        super().standardize_rope_params()


class ModernBertModelCustom(ModernBertModel):
    config_class = ModernBertConfigCustom

    def __init__(self, config: ModernBertConfigCustom):
        self.config = config
        lora_config = getattr(config, "lora_config", {})
        repetition_factor = getattr(config, "repetition_factor", 1)
        repetition_schema = getattr(config, "repetition_schema", "layer_repetition")
        memory_efficient_repetition = getattr(config, "memory_efficient_repetition", False)
        super().__init__(
            config,
            repetition_factor=repetition_factor,
            repetition_schema=repetition_schema,
            memory_efficient_repetition=memory_efficient_repetition,
        )
        if lora_config != {}:
            self._inject_lora(lora_config)

    def _inject_lora(self, lora_config: dict):
        target_modules = lora_config.get("target_modules", ["query", "value"])
        r = lora_config.get("r", 8)
        alpha = lora_config.get("alpha", 16)
        dropout = lora_config.get("dropout", 0.0)

        for name, module in self.named_modules():
            if any(target in name for target in target_modules) and isinstance(module, nn.Linear):
                lora_layer = LoRALinear(
                    in_features=module.in_features,
                    out_features=module.out_features,
                    bias=module.bias is not None,
                    r=r,
                    alpha=alpha,
                    dropout=dropout,
                ).to(module.weight.device)

                lora_layer.weight.data = module.weight.data.clone()
                if module.bias is not None:
                    lora_layer.bias.data = module.bias.data.clone()

                parent_name = name.rsplit(".", 1)[0]
                child_name = name.rsplit(".", 1)[1]
                parent_module = self.get_submodule(parent_name)
                setattr(parent_module, child_name, lora_layer)


class ModernBertForMaskedLM(ModernBertPreTrainedModel):
    _tied_weights_keys = {"decoder.weight": "model.embeddings.tok_embeddings.weight"}

    def __init__(
        self,
        config: ModernBertConfig,
        repetition_factor: int = 1,
        repetition_schema: str = "layer_repetition",
        memory_efficient_repetition: bool = False,
    ):
        super().__init__(config)
        self.config = config
        self.model = ModernBertModel(
            config, repetition_factor, repetition_schema, memory_efficient_repetition
        )

        embedding_size = getattr(config, "embedding_size", None)
        if embedding_size is not None:
            self.head = ModernBertPredictionHeadFactorized(config, embedding_size)
            self.decoder = nn.Linear(embedding_size, config.vocab_size, bias=config.decoder_bias)
        else:
            self.head = ModernBertPredictionHead(config)
            self.decoder = nn.Linear(
                config.hidden_size, config.vocab_size, bias=config.decoder_bias
            )

        self.sparse_prediction = self.config.sparse_prediction
        self.sparse_pred_ignore_index = self.config.sparse_pred_ignore_index

        self.post_init()

    def get_output_embeddings(self):
        return self.decoder

    def set_output_embeddings(self, new_embeddings: nn.Linear):
        self.decoder = new_embeddings

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor] | MaskedLMOutput:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        last_hidden_state = outputs[0]

        if self.sparse_prediction and labels is not None:
            labels = labels.view(-1)
            last_hidden_state = last_hidden_state.view(labels.shape[0], -1)

            mask_tokens = labels != self.sparse_pred_ignore_index
            last_hidden_state = last_hidden_state[mask_tokens]
            labels = labels[mask_tokens]

        logits = self.decoder(self.head(last_hidden_state))

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, vocab_size=self.config.vocab_size, **kwargs)

        return MaskedLMOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class ModernBertForMaskedLMCustom(ModernBertForMaskedLM):
    config_class = ModernBertConfigCustom

    def __init__(
        self,
        config: ModernBertConfigCustom,
    ):
        repetition_factor = getattr(config, "repetition_factor", 1)
        repetition_schema = getattr(config, "repetition_schema", "layer_repetition")
        memory_efficient_repetition = getattr(config, "memory_efficient_repetition", False)
        super().__init__(
            config,
            repetition_factor=repetition_factor,
            repetition_schema=repetition_schema,
            memory_efficient_repetition=memory_efficient_repetition,
        )
        self._reinit_factorized_weights()

    def set_repetition_factor(self, factor: int | str, schema: str | None = None) -> None:
        self.model.set_repetition_factor(factor, schema)

    @property
    def needs_repetition_sync(self) -> bool:
        rf = self.model.repetition_factor
        if isinstance(rf, str):
            has_repetition = any(len(v) > 1 for v in self.model._repetition_groups.values())
            return has_repetition and not self.model.memory_efficient_repetition
        return rf > 1 and not self.model.memory_efficient_repetition

    def sync_repetition_gradients(self) -> None:
        self.model.sync_repetition_gradients()

    def sync_repetition_weights(self) -> None:
        self.model.sync_repetition_weights()

    @torch.no_grad()
    def _reinit_factorized_weights(self):
        if not isinstance(self.model.embeddings, ModernBertEmbeddingsFactorized):
            return

        cutoff_factor = self.config.initializer_cutoff_factor
        if cutoff_factor is None:
            cutoff_factor = 3
        std_emb = self.config.initializer_range
        std_out = self.config.initializer_range / math.sqrt(2.0 * self.config.num_hidden_layers)

        nn.init.trunc_normal_(
            self.model.embeddings.tok_embeddings.weight,
            mean=0.0,
            std=std_emb,
            a=-cutoff_factor * std_emb,
            b=cutoff_factor * std_emb,
        )
        nn.init.trunc_normal_(
            self.model.embeddings.embedding_projection.weight,
            mean=0.0,
            std=std_emb,
            a=-cutoff_factor * std_emb,
            b=cutoff_factor * std_emb,
        )
        nn.init.trunc_normal_(
            self.head.dense.weight,
            mean=0.0,
            std=std_out,
            a=-cutoff_factor * std_out,
            b=cutoff_factor * std_out,
        )
        if self.head.dense.bias is not None:
            nn.init.zeros_(self.head.dense.bias)


class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.r = r
        self.in_features = in_features
        self.out_features = out_features
        self.scaling = alpha / r

        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.lora_A = nn.Parameter(torch.empty((r, in_features)))
        self.lora_B = nn.Parameter(torch.empty((out_features, r)))

        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        base_out = nn.functional.linear(x, self.weight, self.bias)
        lora_out = self.dropout(x) @ self.lora_A.T @ self.lora_B.T * self.scaling
        return base_out + lora_out


class ModernBertForMaskedLMLoRA(ModernBertForMaskedLMCustom):
    config_class = ModernBertConfigCustom

    def __init__(
        self,
        config: ModernBertConfigCustom,
    ):
        lora_config = getattr(config, "lora_config", {})
        super().__init__(config)

        if lora_config != {}:
            self._inject_lora(lora_config)

    def _inject_lora(self, lora_config: dict):
        target_modules = lora_config.get("target_modules", ["query", "value"])
        r = lora_config.get("r", 8)
        alpha = lora_config.get("alpha", 16)
        dropout = lora_config.get("dropout", 0.0)

        for name, module in self.named_modules():
            if any(target in name for target in target_modules) and isinstance(module, nn.Linear):
                lora_layer = LoRALinear(
                    in_features=module.in_features,
                    out_features=module.out_features,
                    bias=module.bias is not None,
                    r=r,
                    alpha=alpha,
                    dropout=dropout,
                ).to(module.weight.device)

                lora_layer.weight = module.weight
                if module.bias is not None:
                    lora_layer.bias = module.bias

                parent_name = name.rsplit(".", 1)[0]
                child_name = name.rsplit(".", 1)[1]
                parent_module = self.get_submodule(parent_name)
                setattr(parent_module, child_name, lora_layer)
