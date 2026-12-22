"""Train the MiniMax-H3 t2va backbone on cached latents with Booster and FSDP."""

import argparse
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict
from torch.distributed.fsdp import CPUOffload, MixedPrecision
from torch.distributed.fsdp.wrap import CustomPolicy

import colossalai
from colossalai.accelerator import get_accelerator
from colossalai.booster import Booster
from colossalai.booster.plugin import TorchFSDPPlugin
from colossalai.cluster import ProcessGroupMesh
from colossalai.interface import OptimizerWrapper
from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.shardformer.layer import ParallelModule
from colossalai.shardformer.modeling.minimax_h3 import MiniMaxH3TrainingModel
from colossalai.shardformer.policies.minimax_h3 import MiniMaxH3Policy
from examples.images.minimax_h3.training import enable_deterministic_replay, training_batch


def build_model(path, tiny, rank):
    config = MiniMaxH3TrainingModel.load_config(path)
    if tiny:
        config.update(
            num_layers=1,
            num_refiner_layers=1,
            num_attention_heads=2,
            attention_head_dim=32,
            hidden_size=32,
            ffn_dim=64,
            freq_dim=16,
            time_embed_hidden_dim=32,
            time_embed_dim=16,
            rope_freq_dim=4,
        )
    # Load on the first DP replica. Other ranks receive one FSDP unit at a time, including RoPE buffers.
    if rank != 0:
        with torch.device("meta"):
            return MiniMaxH3TrainingModel.from_config(config)
    if tiny:
        return MiniMaxH3TrainingModel.from_config(config)
    return MiniMaxH3TrainingModel.from_pretrained(path, torch_dtype=torch.float32)


def apply_policy(model, backend=None, tp_group=None, sp=False):
    """Apply the H3 policy before wrapping each tensor-parallel slice in FSDP."""
    config = ShardConfig(
        enable_tensor_parallelism=tp_group is not None,
        tensor_parallel_process_group=tp_group,
        enable_sequence_parallelism=sp,
        sequence_parallel_process_group=tp_group if sp else None,
    )
    model, _ = ShardFormer(config).optimize(model, policy=MiniMaxH3Policy(backend))
    if tp_group is not None:
        # DCP saves each TP slice separately. FSDP must see local parameters so that
        # ParallelModule.state_dict does not gather the TP weights a second time.
        for module in model.modules():
            if isinstance(module, ParallelModule):
                for name, param in module.named_parameters(recurse=False):
                    setattr(module, name, torch.nn.Parameter(param.detach(), requires_grad=param.requires_grad))
    return model


def fsdp_plugin(model, cpu_offload=False, process_group=None):
    # Keep the root in FP32 for positions, times, targets, input projections and prediction heads.
    blocks = {model.token_refiner, model.norm_out, model.context_embedder, *model.transformer_blocks}

    def wrap(module):
        if module not in blocks:
            return False
        # AdaLN applies SiLU to the original FP32 time embedding before casting internally.
        return dict(
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                cast_forward_inputs=module is model.context_embedder,
            )
        )

    plugin = TorchFSDPPlugin(
        process_group=process_group,
        auto_wrap_policy=CustomPolicy(wrap),
        sync_module_states=True,
        param_init_fn=(
            (lambda m: m.to_empty(device=torch.cuda.current_device(), recurse=False))
            if dist.get_rank(process_group)
            else None
        ),
        cpu_offload=CPUOffload(offload_params=cpu_offload),
    )

    if process_group is not None:
        # FSDP's flat-parameter optimizer checkpoint path broadcasts from global
        # rank zero, which does not belong to every DP subgroup.
        plugin.fsdp_kwargs["use_orig_params"] = True
    return plugin


def checkpoint(path, model, optimizer, scheduler, *, restore, process_group=None):
    # Keep optimizer moments sharded instead of gathering the full AdamW state on rank zero.
    options = StateDictOptions(cpu_offload=True)
    weights, moments = get_state_dict(model, optimizer, options=options)
    state = dict(model=weights, optimizer=moments, scheduler=scheduler.state_dict())
    if restore:
        dcp.load(state, checkpoint_id=path, process_group=process_group)
        set_state_dict(model, optimizer, model_state_dict=weights, optim_state_dict=moments, options=options)
        scheduler.load_state_dict(state["scheduler"])
        if process_group is not None:
            # Each TP slice has its own checkpoint. All ranks must resume from the same update.
            step = torch.tensor([scheduler.last_epoch], device=get_accelerator().get_current_device())
            steps = step.new_empty(dist.get_world_size())
            dist.all_gather_into_tensor(steps, step)
            if not (steps == steps[0]).all():
                raise ValueError(f"Inconsistent checkpoint steps across TP slices: {steps.tolist()}")
    else:
        dcp.save(state, checkpoint_id=path, process_group=process_group)


def sync_tp_replicas(model, group):
    # TP peers own the same FSDP shard of each replicated parameter. These gradients
    # are already complete (including partial norm sums), but independent backward
    # reductions can round differently. Keep AdamW moments identical across peers.
    device = get_accelerator().get_current_device()
    for module in model.modules():
        if isinstance(module, ParallelModule):
            continue
        for param in module.parameters(recurse=False):
            grad = param.grad
            if grad is None or not grad.numel():
                continue
            buf = grad.to(device)
            dist.all_reduce(buf, op=dist.ReduceOp.AVG, group=group)
            if buf is not grad:
                grad.copy_(buf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="H3 Diffusers transformer directory")
    parser.add_argument("--samples", type=Path, nargs="+", required=True, help="Prepared .safetensors files")
    parser.add_argument("--out", type=Path, help="Write a sharded training checkpoint after the last step")
    parser.add_argument("--export", action="store_true", help="Also gather Diffusers weights on rank zero")
    parser.add_argument("--steps", type=int, default=3, help="Total steps, including restored steps")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--tp-size", type=int, choices=[1, 2], default=1)
    parser.add_argument("--sp", action="store_true", help="Shard residual activations across the TP group")
    parser.add_argument("--backend", choices=["auto", "sdpa", "fa2", "fa3"])
    parser.add_argument("--logit-normal", action="store_true", help="Sample independent shifted logit-normal times")
    parser.add_argument("--video-shift", type=float, default=1.0)
    parser.add_argument("--audio-shift", type=float, default=1.0)
    parser.add_argument("--cpu-offload", action="store_true", help="Keep FSDP shards and optimizer state on the host")
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic algorithms for exact replay")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--tiny", action="store_true", help="Randomly initialize a reduced backbone")
    args = parser.parse_args()
    if args.export and not args.out:
        parser.error("--export requires --out")
    if args.sp and args.tp_size == 1:
        parser.error("--sp requires --tp-size 2")
    if args.export and args.tp_size > 1:
        parser.error("Diffusers export requires --tp-size 1")
    if args.deterministic:
        enable_deterministic_replay()
    colossalai.launch_from_torch(seed=args.seed)
    rank, world = dist.get_rank(), dist.get_world_size()
    if world % args.tp_size:
        parser.error("World size must be divisible by --tp-size")
    replicas = world // args.tp_size
    replica, tp_rank = divmod(rank, args.tp_size)
    dp_group = tp_group = None
    checkpoint_dir = Path("training")
    backbone = build_model(args.model, args.tiny, replica).train()
    if args.tp_size > 1:
        mesh = ProcessGroupMesh(replicas, args.tp_size)
        dp_group = mesh.get_group_along_axis(0)
        tp_group = mesh.get_group_along_axis(1)
        checkpoint_dir /= f"tp{args.tp_size}-rank{tp_rank}"
    backbone = apply_policy(backbone, args.backend, tp_group, args.sp)
    backbone.enable_gradient_checkpointing()
    booster = Booster(plugin=fsdp_plugin(backbone, args.cpu_offload, dp_group))
    # Creating AdamW earlier keeps every original parameter alive while FSDP replaces it.
    model, *_ = booster.boost(backbone)
    optimizer = OptimizerWrapper(torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer.unwrap(), step_size=1, gamma=0.99)
    if args.resume:
        checkpoint(
            args.resume / checkpoint_dir,
            model.unwrap(),
            optimizer.unwrap(),
            scheduler,
            restore=True,
            process_group=dp_group,
        )
    if args.steps <= scheduler.last_epoch:
        parser.error("--steps must exceed the restored step")
    for step in range(scheduler.last_epoch, args.steps):
        index = step * replicas + replica
        cached = load_file(args.samples[index % len(args.samples)])
        batch = training_batch(
            **cached,
            patch_size=backbone.config.patch_size,
            generator=torch.Generator().manual_seed(args.seed + index),
            logit_normal=args.logit_normal,
            video_shift=args.video_shift,
            audio_shift=args.audio_shift,
        )
        outputs = model(**{key: value.cuda() for key, value in batch.items()})
        losses = torch.stack([outputs["video_loss"], outputs["audio_loss"]]).detach()
        dist.all_reduce(losses, op=dist.ReduceOp.AVG, group=dp_group)
        if not torch.isfinite(losses).all():
            raise FloatingPointError(f"Non-finite modality loss at step {step + 1}")
        booster.backward(outputs["loss"], optimizer)
        if args.tp_size > 1:
            sync_tp_replicas(model, tp_group)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        if rank == 0:
            print(f"step {step + 1}: video={losses[0].item():.8f}, audio={losses[1].item():.8f}", flush=True)
    if args.out:
        checkpoint(
            args.out / checkpoint_dir,
            model.unwrap(),
            optimizer.unwrap(),
            scheduler,
            restore=False,
            process_group=dp_group,
        )
        if args.export:
            booster.save_model(model, str(args.out / "diffusion_pytorch_model.safetensors"), use_safetensors=True)
        if rank == 0:
            backbone.save_config(str(args.out))
    dist.barrier()
    if args.tp_size > 1:
        mesh.destroy_mesh_process_groups()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
