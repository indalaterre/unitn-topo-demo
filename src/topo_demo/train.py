import torch
from torch.nn.utils.rnn import pad_sequence


def build_batch(
    motions,
    captions,
    model,
    tokenizer,
    tower,
    projector,
    prompts,
    prompt_ids,
    motion_id,
    cfg,
    device,
):

    if not motions or len(motions) != len(captions):
        raise ValueError(f"Expected one caption per motion: Motions: {len(motions)}; Captions: {len(captions)}")

    embedding_layer = model.get_input_embeddings()
    dtype = embedding_layer.weight.dtype

    motions = [
        motion.to(device=device, dtype=dtype)
        for motion in motions
    ]

    with torch.no_grad():
        encoded_motions = encode_motion(motions,
                                        vision_tower=tower,
                                        projector=projector,
                                        window_size=cfg.motion.window_size,
                                        step=cfg.motion.stride)

    if len(encoded_motions) != len(captions):
        raise ValueError(f"Motion encoder returned the wrong batch size. Returned {len(encoded_motions)}")

    masks = []
    targets = []
    sequences = []
    motion_masks = []

    for index, (motion_vectors, caption) in enumerate(
        zip(encoded_motions, captions, strict=True)
    ):
        full_ids = tokenizer.apply_chat_template(
            prompts + build_assistant_prompt(caption),
            tokenize=True,
            return_dict=False,
            add_generation_prompt=False,
        )


        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError(
                "Prompt is not a prefix of the training sequence"
            )

        if full_ids.count(motion_id) != 1:
            raise ValueError(
                f"Example {index}: expected exactly one motion marker"
            )

        input_ids = torch.tensor(
            full_ids,
            dtype=torch.long,
            device=device,
        )

        position = full_ids.index(motion_id)

        if position >= len(prompt_ids):
            raise ValueError(
                "Motion marker must belong to the prompt"
            )

        with torch.no_grad():
            text_vectors = embedding_layer(input_ids)

            sequence = torch.cat(
                [
                    text_vectors[:position],
                    motion_vectors,
                    text_vectors[position + 1:]
                ],
                dim=0
            )

        caption_ids = input_ids[len(prompt_ids):]
        if caption_ids.numel() == 0:
            raise ValueError(f"Example {index}: no caption targets")

        prefix_length = len(prompt_ids) - 1 + motion_vectors.shape[0]


        labels = torch.cat(
            [
                input_ids.new_full((prefix_length,), -100),
                caption_ids
            ],
            dim=0,
        )

        if sequence.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Example {index}: embedding and label lengths differ"
            )

        motion_mask = torch.zeros(sequence.shape[0], dtype=torch.bool, device=device)

        motion_start, motion_end = position, position + motion_vectors.shape[0]
        motion_mask[motion_start:motion_end] = True

        motion_masks.append(motion_mask)

        targets.append(labels)
        sequences.append(sequence)
        masks.append(torch.ones_like(labels))

    input_embeds = pad_sequence(sequences,
                                batch_first=True,
                                padding_value=0.0)
    labels = pad_sequence(targets,
                          batch_first=True,
                          padding_value=-100)
    attention_mask = pad_sequence(masks,
                                  batch_first=True,
                                  padding_value=0)

    motion_masks = pad_sequence(motion_masks, batch_first=True, padding_value=False)

    batch = {
        "labels": labels,
        "inputs_embeds": input_embeds,
        "attention_mask": attention_mask
    }

    return batch, motion_masks


def build_prompts():
    return [
        {
            "role": "system",
            "content": (
                "You're a helpful language and vision assistant"
                "You can understand the content the user provides"
            )
        },
        {
            "role": "user",
            "content": (
                "<motion>\n"
                "Describe each action in temporal order. "
                "Format each action as 'MM:SS:mmm - description', "
                "using its start time."
            ),
        }
    ]

def build_assistant_prompt(caption):
    return [
        {
            "role": "assistant",
            "content": caption
        }
    ]

def encode_motion(motions, vision_tower, projector, window_size=16, step=8):
    patches_by_motion = motion_to_patch(motions, window_size, step)
    return [
        projector(vision_tower(patches))
        for patches in patches_by_motion
    ]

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