import os
import torch
import hydra
import torch.distributed as dist

from omegaconf import DictConfig

from topo_demo.dataset import build_compmo_dataloader
from topo_demo.loss import build_activation_losses, activation_joint_backward
from topo_demo.models import load_tokenizer, load_llama, load_tower_and_projector, iter_lora_projection
from topo_demo.topography import LearnedTopoWeights, prepare_topography
from topo_demo.train import build_batch, build_prompts


@hydra.main(version_base="1.4", config_path="topo_demo/conf", config_name="config")
def main(cfg: DictConfig):
    device = init_training_device(cfg)

    torch.manual_seed(cfg.seed)

    tokenizer = load_tokenizer(cfg.stage1.checkpoint)

    activation_cache = {}
    llama_model = load_llama(cfg)
    llama_model.resize_token_embeddings(len(tokenizer))

    def capture_module_output(n):
        def hook(_, __, output):
            activation_cache[n] = output
        return hook


    for name, parameter in llama_model.named_parameters():
        parameter.requires_grad_('lora_' in name)


    vision_tower, llama_projector = load_tower_and_projector(cfg, llama_model.config.hidden_size)

    dataloader = build_compmo_dataloader(batch_size=cfg.training.batch,
                                         num_workers=cfg.training.workers)

    prompt = tokenizer.apply_chat_template(
        build_prompts(),
        tokenize=False,
        add_generation_prompt=True
    )

    batch = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids, attention_mask = batch.input_ids, batch.attention_mask

    motion_id = tokenizer.convert_tokens_to_ids('<motion>')
    positions = (input_ids[0] == motion_id).nonzero(as_tuple=True)[0]
    if positions.numel() != 1:
        raise ValueError(f"Expected one <motion> marker, found {positions.numel()}")

    llama_model.train()
    llama_model.config.use_cache = False

    llm_prompts = build_prompts()
    prompt_ids = tokenizer.apply_chat_template(
        llm_prompts,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True)

    adapter = 'default'

    lora_modules = dict(
        sorted(iter_lora_projection(llama_model, adapter))
    )
    groups = {
        name: (
            module.lora_A[adapter].weight,
            module.lora_B[adapter].weight,
        )
        for name, module in lora_modules.items()
    }

    activation_handles = [
        module.register_forward_hook(capture_module_output(name))
        for name, module in lora_modules.items()
        if cfg.topography.rho != 0
    ]

    parameters = [
        parameter
        for group in groups.values()
        for parameter in group
    ]

    if len({id(p) for p in parameters}) != len(parameters):
        raise ValueError(
            "Gradient matching requires disjoint parameter groups"
        )

    if {id(p) for p in parameters} != {
        id(p)
        for p in llama_model.parameters()
        if p.requires_grad
    }:
        raise ValueError(
            "Some trainable parameters are outside the LoRA groups"
        )

    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr)

    weight_config = {
        "count": len(groups),
        "rho": cfg.topography.rho,
        "rho_max": cfg.topography.rho_max,
        "warmup_steps": cfg.topography.warmup_steps,
        "eps": cfg.topography.epsilon,
    }
    topo_weights = LearnedTopoWeights(**weight_config).to(device)
    topo_weights_opt = torch.optim.SGD(topo_weights.parameters(), lr=cfg.lora.loss.coefficient.lr)

    topology = prepare_topography(
        lora_modules,
        adapter=adapter,
        seed=cfg.seed,
        sigma=cfg.topography.sigma,
        input_channels=False
    )

    start_epoch, global_step = 0, 0
    for step, (motions, labels) in enumerate(dataloader):
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            batch, motion_mask = build_batch(
                motions,
                labels,
                llama_model,
                tokenizer,
                vision_tower,
                llama_projector,
                llm_prompts,
                prompt_ids,
                motion_id,
                cfg,
                device)

        activation_cache.clear()
        llm_loss = llama_model(**batch, use_cache=False).loss

        response_vectors = {
            name: activation[motion_mask].transpose(0, 1)
            for name, activation in activation_cache.items()
        }

        stats = activation_joint_backward(
            task_loss=llm_loss,
            topo_losses_fn=lambda: build_activation_losses(
                response_vectors,
                topology,
                chunk_size=cfg.topography.distances.chunk_size
            ),
            weights=topo_weights,
            parameters=parameters,
            module_groups=groups,
            topo_coefficients_optimizer=topo_weights_opt
        )

        optimizer.step()

        topo = stats["topo_mean"]
        row = stats["response_norm_mean"]

        topo_text = "off" if topo is None else f"{topo:.6e}"
        row_text = "off" if row is None else f"{row:.3e}"

        ratios = stats["ratios"]
        applied = stats["lambdas"]

        print(
            f"step={step} "
            f"caption={llm_loss.item():.4f} "
            f"topo={topo_text} "
            f"row_norm={row_text} "
            f"weighted_topo={stats['weighted_topo']:.3e} "
            f"lambda_mean={applied.mean().item():.3e} "
            f"ratio_median={ratios.median().item():.4f} "
            f"ratio_max={ratios.max().item():.4f} "
            f"active={(applied > 0).sum().item()}/{len(groups)}"
        )

        activation_cache.clear()
        response_vectors.clear()

        if (cfg.topography.warmup_steps is not None
                and step + 1 >= int(cfg.topography.warmup_steps)):
            break

    for handle in activation_handles:
        handle.remove()


def init_training_device(cfg: DictConfig):
    device_type = cfg.device.type
    if device_type == 'cuda' and cfg.device.distributed:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)

        device = torch.device('cuda', local_rank)
        dist.init_process_group(backend='nccl')
    else:
        device = torch.device(device_type)

    return device

if __name__ == "__main__":
    main()
