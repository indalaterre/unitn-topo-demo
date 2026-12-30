import math

from typing import Any
from time import perf_counter

import torch
import torch.nn as nn


def build_gaussian_neighborhood(
    height: int,
    width: int,
    sigma: float,
    device,
    dtype=torch.float32,
):

    if height < 1 or width < 1 or height * width < 2:
        raise ValueError(
            f"A sheet needs at least two cells: Provided shape is ({(height, width)})",
        )
    if sigma <= 0:
        raise ValueError(f"Sigma must be positive. Provided: {sigma}")

    rows, cols = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )

    positions = torch.stack(
        [rows.flatten(), cols.flatten()],
        dim=1,
    ).to(dtype=dtype)

    first, second = torch.triu_indices(
        height * width,
        height * width,
        offset=1, device=device,
    )

    squared_distances = (positions[first] - positions[second]).square().sum(dim=1)
    targets = torch.exp(-squared_distances / (2 * sigma ** 2))

    return first, second, targets


def gaussian_cosine_loss(weight_rows, sheet):
    first, second, targets = sheet

    normalized = torch.nn.functional.normalize(weight_rows, p=2, dim=1, eps=1e-8)
    similarities = normalized @ normalized.T

    predicted = similarities[first, second]
    return (predicted - targets).square().mean()


def build_more_neighborhood(height: int, width: int):

    if height < 1 or width < 1:
        raise ValueError("Sheet dimensions must be positive")

    pairs = []
    degrees = [0] * (height * width)

    forward_offsets = (
        (0, 1),  # Right
        (1, -1),  # Down-left
        (1, 0),  # Down
        (1, 1),  # Down-right
    )

    for row in range(height):
        for col in range(width):
            cell = row * width + col

            for row_offset, col_offset in forward_offsets:
                neighbor_row = row + row_offset
                neighbor_col = col + col_offset

                if 0 <= neighbor_row < height and 0 <= neighbor_col < width:
                    neighbor = neighbor_row * width + neighbor_col

                    pairs.append((cell, neighbor))

                    degrees[cell] += 1
                    degrees[neighbor] += 1

    return pairs, degrees


def topographic_loss_from_vector(
    update_vectors: torch.Tensor,
    height: int,
    width: int,
):

    if update_vectors.ndim != 2:
        raise ValueError(f"Expected update_vectors with shape {update_vectors.shape}")

    if update_vectors.shape[0] != height * width:
        raise ValueError("Number of vectors must match the sheet size")

    pairs, degrees = build_more_neighborhood(height, width)
    if not pairs:
        return 0

    edges = torch.tensor(pairs, dtype=torch.long, device=update_vectors.device)
    degree = update_vectors.new_tensor(degrees)

    first, second = edges.unbind(dim=1)

    weights = (1 / degree[first] + 1 / degree[second]) / update_vectors.shape[0]

    differences = update_vectors[first] - update_vectors[second]
    distances = torch.linalg.vector_norm(differences, ord=2, dim=1)

    return (weights * distances).sum()


def block_norm(gradients, reference):
    norms = [
        gradient.detach().float().norm()
        for gradient in gradients if gradient is not None
    ]

    if norms:
        return torch.stack(norms).norm()

    return reference.new_zeros((), dtype=torch.float32)


def joint_backward(
    task_loss,
    topo_losses_fn,
    groups,
    weights,
    weight_optimizer,
):

    names = tuple(groups)

    # Computing the task_loss and release the caption graph
    task_loss.backward()

    task_norms = torch.stack(
        [
            block_norm([parameter.grad for parameter in groups[name]], groups[name][0])
            for name in names
        ],
    )

    # No topography is applied. We only keep the LLama loss
    if weights.rho == 0:
        weights.steps.add_(1)
        zero = task_norms.new_zeros(task_norms)

        return {
            "names": names,
            "task_norms": task_norms,
            "topo_norms": zero,
            "ratios": zero,
            "lambdas": zero,
            "topo_mean": None,
            "row_norm_mean": None,
            "weighted_topo": 0.0,
        }

    norms = {}
    losses = {}
    row_norms = {}
    gradients = {}

    for name, loss, row_norm in topo_losses_fn():
        if name not in groups or name in gradients:
            raise ValueError(f"Unexpected or duplicated projection {name}")

        grads = torch.autograd.grad(loss, groups[name])

        gradients[name] = grads
        losses[name] = loss.detach()
        row_norms[name] = row_norm.detach()
        norms[name] = block_norm(grads, groups[name][0])

        del loss

    if set(losses) != set(groups):
        raise ValueError("Losses and parameter groups differ")

    topo_norms = torch.stack([norms[name] for name in names])
    applied_weights = weights.update(task_norms, topo_norms, weight_optimizer)

    with torch.no_grad():
        for name, lambda_coefficient in zip(names, applied_weights.cpu(), strict=True):
            for parameter, gradient in zip(groups[name], gradients[name], strict=True):
                ## Setting the gradient topographic loss gradient weighting with the
                # lambda value
                if parameter.grad is None:
                    ## The parameter has no frozen llama gradient
                    parameter.grad = gradient * lambda_coefficient
                else:
                    parameter.grad.add_(gradient, alpha=lambda_coefficient)

    values = torch.stack([losses[name].detach() for name in names])

    return {
        "names": names,
        "task_norms": task_norms,
        "topo_norms": topo_norms,
        "topo_losses": values,
        "topo_mean": values.mean().item(),
        "row_norm_mean": torch.stack(
            [row_norms[name] for name in names],
        ).mean().item(),
        "weighted_topo": (applied_weights * values).sum().item(),
        "lambdas": applied_weights,
        "ratios": applied_weights * topo_norms / (task_norms + weights.eps),
    }


def build_topographic_losses(
    modules,
    topology,
    adapter='default',
    chunk_size=2048,
):

    if set(modules) != set(topology):
        raise ValueError("Adapters and topology differ")

    for name, module in modules.items():
        start = perf_counter()
        loss, row_norm = projection_topographic_loss(
            module=module,
            state=topology[name],
            adapter=adapter,
            chunk_size=chunk_size,
        )

        forward_done = perf_counter()

        yield name, loss, row_norm

        backward_done = perf_counter()
        print(
            f"{name} "
            f"forward={forward_done - start:.3f}s "
            f"backward_and_stats={backward_done - forward_done:.3f}s "
            f"total={backward_done - start:.3f}s",
            flush=True,
        )


def prepare_topography(
    modules,
    seed,
    adapter='default',
    sigma=1.5,
):

    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('Sigma must be positive and finite')

    generator = torch.Generator().manual_seed(seed)

    topology = {}
    assignments = {}

    for name, module in modules.items():
        B = module.lora_B[adapter].weight

        count, device = B.shape[0], B.device

        if count < 2:
            raise ValueError(
                f'Topography sheet needs at least two channels. Found {count}',
            )

        height = math.isqrt(count)
        while count % height:
            height -= 1

        width = count // height

        ## GATE and UP layers refers to the same MLP intermediate neurons (they are
        # residuals)
        parent, _, kind = name.rpartition('.')
        key = (
            parent + '.gate_up'
            if kind in ('gate_proj', 'up_proj') else name
        )

        if key not in assignments:
            assignments[key] = torch.randperm(count, generator=generator).to(device)
        permutation = assignments[key]
        if permutation.numel() != count:
            raise ValueError('Shared sheet dimensions differ')

        cell = permutation.argsort().to(device=device)
        coords = torch.stack(
            (cell // width, cell % width),
            dim=1,
        )

        topology[name] = {
            'permutation': permutation,
            'coords': coords,
            'sigma': float(sigma),
        }

    if not topology:
        raise ValueError('No LoRA projections found')

    return topology


def projection_topographic_loss(
    module,
    state,
    adapter='default',
    chunk_size=512,
):

    if chunk_size < 1:
        raise ValueError(f'Chunk size must be positive. Provided {chunk_size}')

    lora_a = module.lora_A[adapter].weight
    lora_b = module.lora_B[adapter].weight

    ### This contains the frozen weights of LLama layer
    base = module.get_base_layer().weight.detach()

    scale = float(module.scaling[adapter])

    dtype = torch.float64 if lora_a.dtype == torch.float64 else torch.float32

    with torch.autocast(device_type=lora_a.device.type, enabled=False):
        ## Calculating the LoRA matrix (delta_w = scale * BA)
        delta_w = scale * (lora_b.to(dtype=dtype) @ lora_a.to(dtype=dtype))

        with torch.no_grad():
            row_norm = delta_w.norm(dim=1).mean()

        rows = torch.nn.functional.normalize(
            base.to(dtype=dtype) + delta_w,
            p=2, dim=1, eps=1e-8,
        )

        count = rows.shape[0]
        coords = state['coords'].to(device=lora_a.device, dtype=dtype)

        if coords.shape != (count, 2) or base.shape != delta_w.shape:
            raise ValueError("Projection and sheet dimensions differ")

        loss = GaussianCosineLoss.apply(rows, coords, state['sigma'], chunk_size)
        return loss, row_norm


class LearnedTopoWeights(nn.Module):

    def __init__(
        self,
        count,
        eps=1e-8,
        rho=0.04,
        rho_max=0.04,
        warmup_steps=100,
    ):
        super(LearnedTopoWeights, self).__init__()

        if count < 1:
            raise ValueError("You must consider at least one LoRA projection")

        self.eps = eps
        self.rho = rho
        self.rho_max = rho_max
        self.warmup_steps = warmup_steps

        self.coefficients = nn.Parameter(torch.zeros(count))
        self.register_buffer('steps', torch.zeros((), dtype=torch.long))

    def update(self, task_norms, topo_norms, optimizer):

        task_norms = task_norms.detach()
        topo_norms = topo_norms.detach()

        if not (torch.isfinite(task_norms).all() and torch.isfinite(topo_norms).all()):
            raise FloatingPointError("Floating-point error in topo weights")

        valid = (task_norms > self.eps) & (topo_norms > self.eps)

        targets = torch.where(valid, self.rho * task_norms / (topo_norms + self.eps), 0)
        caps = torch.where(
            valid,
            self.rho_max * task_norms / (topo_norms + self.eps),
            0,
        )

        if self.steps.item() < self.warmup_steps and valid.any():
            optimizer.zero_grad(set_to_none=True)

            balance_loss = (
                .5 * (self.coefficients[valid] - targets[valid]).square().sum()
            )
            balance_loss.backward()

            optimizer.step()

            with torch.no_grad():
                self.coefficients.clamp_min_(0)

        self.steps.add_(1)

        return torch.minimum(self.coefficients.detach(), caps)

class GaussianCosineLoss(torch.autograd.Function):

    @staticmethod
    def forward(ctx, rows, coors, sigma, chunk_size):

        count = rows.shape[0]
        pair_count = count * (count - 1) // 2

        total = rows.new_zeros(())
        row_grad = torch.zeros_like(rows)

        x, y = coors.unbind(dim=1)

        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)

            current = rows[start:stop]
            remaining = rows[start:]

            squared_distance = (x[start:stop, None] - x[start:]).square()
            squared_distance += (y[start:stop, None] - y[start:]).square()

            target = torch.exp(-squared_distance / (2 * sigma ** 2))

            error = current @ remaining.T

            error.sub_(target)
            error.triu_(diagonal=1)

            total.add_(error.square().sum())

            # Each pair contributes to both endpoints
            row_grad[start:stop].addmm_(error, remaining)
            row_grad[start:].addmm_(error.T, current)

        row_grad.mul_(2.0 / pair_count)
        ctx.save_for_backward(row_grad)

        return total / pair_count

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_output, ) = grad_outputs
        (row_grad, ) = ctx.saved_tensors
        return grad_output * row_grad, None, None, None
