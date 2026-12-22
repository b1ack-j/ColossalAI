"""A text-to-audio-video flow-matching objective on the native Diffusers H3 backbone."""

from functools import wraps

import torch
import torch.distributed as dist
from diffusers import MiniMaxH3Transformer3DModel
from torch.nn import functional as F

from ..layer._operation import (
    gather_forward_reducescatter_backward,
    gather_forward_split_backward,
    reduce_backward,
    split_forward_gather_backward,
)


def h3_rms_norm(norm, group, x):
    # Reduce the gradient of the weight view, including when FSDP owns the flat parameter.
    return F.rms_norm(x, norm.normalized_shape, reduce_backward(norm.weight, group), norm.eps)


def h3_norm_out_forward(self, hidden_states, temb, timestep_indices):
    # As in the main blocks, accumulate the repeated row gradients in FP32.
    table = self.linear(F.silu(temb).to(self.linear.weight.dtype))
    rows = table.float() if table.element_size() < 4 else table
    shift, scale = rows.index_select(0, timestep_indices).to(table.dtype).chunk(2, dim=-1)
    return self.norm(hidden_states) * (1.0 + scale) + shift


def h3_block_forward(
    self, hidden_states, temb, adaln_indices, rotary_emb, attention_mask=None, *, group, sp, first, last
):
    rows = adaln_indices.numel()
    if sp:
        size = dist.get_world_size(group)
        padding = -rows % size
        if first:
            if padding:
                hidden_states = F.pad(hidden_states, (0, 0, 0, padding))
            hidden_states = split_forward_gather_backward(hidden_states, 1, group)
        if padding:
            adaln_indices = F.pad(adaln_indices, (0, padding))
        adaln_indices = adaln_indices.chunk(size)[dist.get_rank(group)]

    # Gather the small timestep table, not the per-token activations. SP ranks
    # contribute different rows to its gradient. Accumulate repeated indices in FP32.
    proj = self.adaln_proj.linear
    table = proj(F.silu(temb).to(proj.weight.dtype))
    dtype = table.dtype
    if table.element_size() < 4:
        table = table.float()
    if sp:
        table = gather_forward_reducescatter_backward(table, group, dim=-1)
    else:
        table = gather_forward_split_backward(table, dim=-1, process_group=group)
    shift, scale, gate, ff_shift, ff_scale, ff_gate = table.view(-1, 6 * self.adaln_proj.hidden_size).chunk(6, dim=-1)

    def lookup(t):
        return t.index_select(0, adaln_indices).to(dtype)

    x = self.norm1(hidden_states) * (1.0 + lookup(scale)) + lookup(shift)
    hidden_states = hidden_states + lookup(gate) * self.attn(x, rotary_emb, attention_mask)
    x = self.norm2(hidden_states) * (1.0 + lookup(ff_scale)) + lookup(ff_shift)
    hidden_states = hidden_states + lookup(ff_gate) * self.ff(x)
    if sp and last:
        hidden_states = gather_forward_split_backward(hidden_states, 1, group)[:, :rows]
    return hidden_states


class MiniMaxH3TrainingModel(MiniMaxH3Transformer3DModel):
    """Add equally weighted per-modality mean velocity losses to H3's two predictions."""

    @wraps(MiniMaxH3Transformer3DModel.__init__)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # FSDP exposes linear weights as tensor views during forward. Diffusers 0.40
        # queries each projection's parameters, then buffers, to select its input dtype.
        projections = [
            self.proj_in,
            self.audio_proj_in,
            self.context_embedder,
            self.time_embedder.linear_1,
            self.proj_out,
            self.norm_out.linear,
            *(block.adaln_proj.linear for block in self.transformer_blocks),
        ]
        for projection in projections:
            projection.register_buffer(
                "_compute_dtype", torch.empty(0, dtype=projection.weight.dtype), persistent=False
            )

    def forward(self, *, video_target, audio_target, **model_inputs):
        output = super().forward(**model_inputs)
        video_loss = _velocity_mse(output.sample, video_target)
        audio_loss = _velocity_mse(output.audio_sample, audio_target)
        return dict(
            video=output.sample,
            audio=output.audio_sample,
            video_loss=video_loss,
            audio_loss=audio_loss,
            loss=(video_loss + audio_loss) * 0.5,
        )


def _velocity_mse(prediction, target):
    # Accumulate half-precision errors in FP32 while preserving the numerical tool's FP64 reference.
    if prediction.element_size() < 4:
        prediction = prediction.float()
    return F.mse_loss(prediction, target.to(prediction.dtype))
