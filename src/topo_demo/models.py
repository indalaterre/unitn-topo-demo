import torch
import torch.nn as nn

from peft import get_peft_model, LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM

MOTION_TOKEN = '<motion>'


def load_tokenizer(checkpoint_path):
    print(f"Checkpoint {checkpoint_path} loaded")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, use_fast=False)

    if tokenizer.pad_token is None:
        if tokenizer.unk_token is None:
            raise ValueError(f"Tokenizer from {checkpoint_path} as neither pad_token nor unk_token defined")

        tokenizer.pad_token = tokenizer.unk_token

    if MOTION_TOKEN not in tokenizer.get_vocab():
        tokenizer.add_tokens([MOTION_TOKEN], special_tokens=True)

    return tokenizer


def load_llama(config, device='cpu'):
    llama_model = AutoModelForCausalLM.from_pretrained(
        config.llm.model.base,
        dtype=torch.float32,
        low_cpu_mem_usage=True).to(device)

    llama_model = apply_lora_to_llama(llama_model, config)

    print(f'Loading Llama {config.llm.model.base}. Device: {device}')
    print('Llama model architecture:')
    print(llama_model)

    return llama_model


def apply_lora_to_llama(llama_model, config):
    target_modules = [
        # Self attention QKV-O modules
        'q_proj', 'k_proj', 'v_proj', 'o_proj',
        # Feed-FWD MLP
        'gate_proj', 'up_proj', 'down_proj'
    ]

    target_modules = ['down_proj']

    lora_config = LoraConfig(r=config.lora.rank,
                             bias='none',
                             lora_dropout=config.lora.dropout,
                             task_type='CAUSAL_LM',
                             lora_alpha=config.lora.alpha,
                             target_modules=target_modules)

    return get_peft_model(llama_model, lora_config)


def motion_to_patch(motions, window_size=16, step=8):
    motion_patches = []

    for motion in motions:
        frames_count = motion.shape[0]
        if frames_count < window_size:
            raise ValueError(
                f"Motion has {frames_count} frames; at least {window_size} are required"
            )

        # [frames_count, 22, 3] => [frames_count, 66]
        motion = motion.reshape(frames_count, -1)

        patches = []
        for i in range(0, len(motion) - window_size + 1, step):
            patch = motion[i:i + window_size].reshape(1, -1)
            patches.append(patch)

        # Merges all the elements of patches into one single array
        patches = torch.cat(patches, dim=0)
        motion_patches.append(patches)

    return motion_patches


def build_vision_tower(config):
    if config.tower.type == 'mlp':
        vision_tower_module = nn.Sequential(
            nn.Linear(config.dim, config.tower.hidden_size),
            nn.ReLU(),
            nn.Linear(config.tower.hidden_size, config.projector_dim),
            nn.Dropout(0.0),
        )
    else:
        raise ValueError(f'VisionTower of type {config.tower.type} not implemented')

    return vision_tower_module


def build_motion_to_llama_projector(config, llama_input_size):
    projector = nn.Linear(config.projector_dim, llama_input_size)
    return projector


def load_tower_and_projector(
    config,
    llama_size,
    device='cpu'
):

    print(f'Loading tower/projector pretrained weights from {config.stage1.motion_weights}')

    stage1_state = torch.load(config.stage1.motion_weights,
                              map_location=device,
                              weights_only=True)

    projector = build_motion_to_llama_projector(config.motion, llama_size)
    tower = build_vision_tower(config.motion)

    tower_prefix = 'model.vision_tower.'
    tower_state = {
        key.removeprefix(tower_prefix): value
        for key, value in stage1_state.items()
        if key.startswith(tower_prefix)
    }

    projector_prefix = 'model.mm_projector.'
    projector_state = {
        key.removeprefix(projector_prefix): value
        for key, value in stage1_state.items()
        if key.startswith(projector_prefix)
    }

    if not tower_state or not projector_state:
        raise KeyError("Checkpoint is missing vision-tower or projector weights")

    tower.load_state_dict(tower_state, strict=True)
    projector.load_state_dict(projector_state, strict=True)

    for module in (tower, projector):
        module.to(device=device)
        module.requires_grad_(False)
        module.eval()

    return tower, projector


def encode_motion(motions, vision_tower, projector, window_size=16, step=8):
    patches_by_motion = motion_to_patch(motions, window_size, step)
    return [
        projector(vision_tower(patches))
        for patches in patches_by_motion
    ]

def iter_lora_projection(model, adapter='default'):
    for name, module in model.named_modules():
        if (hasattr(module, 'lora_A')
                and hasattr(module, 'lora_B')
                and adapter in module.lora_A
                and adapter in module.lora_B):
            yield name, module