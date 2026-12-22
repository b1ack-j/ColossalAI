from functools import partial

import torch.distributed as dist
import torch.nn.functional as F

from ..layer import ColoAttention, FusedLinear1D_Col, Linear1D_Col, Linear1D_Row
from .base_policy import ModulePolicyDescription, Policy, SubModuleReplacementDescription


class H3AttentionProcessor:
    """Use ColoAttention for H3's joint, bidirectional self-attention."""

    def __init__(self, backend):
        self.backend = backend

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

        if attn.fused_projections:
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        # SP pads only the residual stream. Never let padded keys enter softmax.
        padding = q.size(1) - rotary_emb[0].size(0) if rotary_emb is not None else 0
        if padding > 0:
            q, k, v = q[:, :-padding], k[:, :-padding], v[:, :-padding]
        q = attn.norm_q(q.unflatten(-1, (-1, attn.head_dim)))
        k = attn.norm_k(k.unflatten(-1, (-1, attn.head_dim)))
        v = v.unflatten(-1, (-1, attn.head_dim))
        if rotary_emb is not None:
            q = _apply_rotary_emb(q, *rotary_emb)
            k = _apply_rotary_emb(k, *rotary_emb)
        output = ColoAttention.attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attention_mask=attention_mask, backend=self.backend
        )
        output = output.transpose(1, 2).flatten(2)
        if padding > 0:
            output = F.pad(output, (0, 0, 0, padding))
        return attn.to_out[1](attn.to_out[0](output))


def set_attention_backend(model, backend):
    for block in model.transformer_blocks:
        block.attn.set_processor(H3AttentionProcessor(backend))
    return model


class MiniMaxH3Policy(Policy):
    """Shard the joint H3 blocks while keeping the text refiner and prediction heads replicated."""

    def __init__(self, attention_backend=None):
        super().__init__()
        self.attention_backend = attention_backend

    def config_sanity_check(self):
        cfg = self.shard_config
        tp = cfg.tensor_parallel_size
        if self.pipeline_stage_manager:
            raise NotImplementedError("MiniMax-H3 does not support pipeline parallelism")
        if cfg.enable_sequence_parallelism:
            if tp == 1 or cfg.sequence_parallelism_mode != "split_gather":
                raise ValueError("H3 sequence parallelism requires split_gather on the tensor parallel group")
            if dist.get_process_group_ranks(
                cfg.sequence_parallel_process_group or dist.group.WORLD
            ) != dist.get_process_group_ranks(cfg.tensor_parallel_process_group or dist.group.WORLD):
                raise ValueError("H3 sequence and tensor parallel groups must have the same ranks")
        if tp > 1:
            if cfg.fp8_communication:
                raise NotImplementedError("H3 tensor parallelism does not support FP8 communication")
            config = self.model.config
            width = self.model.transformer_blocks[0].adaln_proj.linear.out_features
            if config.num_attention_heads % tp or config.ffn_dim % tp or width % tp:
                raise ValueError(
                    "H3 attention heads, FFN width and AdaLN projection width must be divisible by TP size"
                )
            if any(block.attn.fused_projections for block in self.model.transformer_blocks):
                raise ValueError("Unfuse H3 QKV projections before applying tensor parallelism")

    def preprocess(self):
        backend = self.attention_backend
        if backend is not None:
            return set_attention_backend(self.model, backend)
        if self.shard_config.enable_flash_attention or self.shard_config.enable_sequence_parallelism:
            # Honor an explicit model-zoo backend when applying the default policy.
            default = "auto" if self.shard_config.enable_flash_attention else "sdpa"
            for block in self.model.transformer_blocks:
                if not isinstance(block.attn.processor, H3AttentionProcessor):
                    block.attn.set_processor(H3AttentionProcessor(default))
        return self.model

    def module_policy(self):
        tp = self.shard_config.tensor_parallel_size
        if tp == 1:
            return {}
        config = self.model.config
        mode = dict(seq_parallel_mode=self.shard_config.sequence_parallelism_mode)
        replace = SubModuleReplacementDescription
        return {
            "MiniMaxH3TransformerBlock": ModulePolicyDescription(
                attribute_replacement={
                    "attn.heads": config.num_attention_heads // tp,
                    "attn.inner_dim": config.num_attention_heads // tp * config.attention_head_dim,
                },
                sub_module_replacement=[
                    replace("attn.to_q", Linear1D_Col, mode),
                    replace("attn.to_k", Linear1D_Col, mode),
                    replace("attn.to_v", Linear1D_Col, mode),
                    replace("attn.to_out.0", Linear1D_Row, mode),
                    # Each rank needs matching slices of both halves of packed SwiGLU.
                    replace("ff.net.0.proj", FusedLinear1D_Col, dict(split_sizes=[config.ffn_dim] * 2, **mode)),
                    replace("ff.net.2", Linear1D_Row, mode),
                    replace("adaln_proj.linear", Linear1D_Col),
                ],
            )
        }

    def postprocess(self):
        if self.shard_config.tensor_parallel_size == 1:
            return self.model
        from ..modeling.minimax_h3 import h3_block_forward, h3_norm_out_forward, h3_rms_norm

        group = self.shard_config.tensor_parallel_process_group or dist.group.WORLD
        sp = self.shard_config.enable_sequence_parallelism
        self.model.norm_out.forward = partial(h3_norm_out_forward, self.model.norm_out)
        blocks = self.model.transformer_blocks
        for i, block in enumerate(blocks):
            # These shared weights see disjoint heads (Q/K) or sequence rows (SP).
            norms = [block.attn.norm_q, block.attn.norm_k]
            if sp:
                norms.extend([block.norm1, block.norm2])
            for norm in norms:
                norm.forward = partial(h3_rms_norm, norm, group)
            block.forward = partial(
                h3_block_forward, block, group=group, sp=sp, first=i == 0, last=i == len(blocks) - 1
            )
        return self.model
