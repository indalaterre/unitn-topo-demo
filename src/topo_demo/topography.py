import math

from functools import lru_cache
from typing import Any, Tuple
from time import perf_counter

import torch
import torch.nn as nn
from networkx.algorithms import similarity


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
        zero = torch.zeros_like(task_norms)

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
    input_channels=False
):

    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('Sigma must be positive and finite')

    generator = torch.Generator().manual_seed(seed)

    topology = {}
    assignments = {}

    for name, module in modules.items():
        if input_channels:
            matrix = module.lora_A[adapter].weight
            count = matrix.shape[1]
        else:
            matrix = module.lora_B[adapter].weight
            count = matrix.shape[0]

        device = matrix.device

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
            'shape': (height, width),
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
        coords = state['coords'].to(device=rows.device)

        if coords.shape != (count, 2) or base.shape != delta_w.shape:
            raise ValueError("Projection and sheet dimensions differ")

        loss = GaussianCosineLoss.apply(rows, coords, state['sigma'], chunk_size, state.get('shape'))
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

    """
    This class is computing the topographic loss using the following formula:
        L = 1/P * sum[([(z_i).T @ z_j] - G_ij)^2] where i < j and P = N(N-1)/2
    Where:
        - z_i is the i-th neuron normalized activation across motion windows. It's
          one row of Z
        - (z_i).T @ z_j is similarity of activations between two neurons
        - G_ij is the expected similarity between i-th and j-th neurons calculated
          using a Gaussian kernel [μ=0, σ=provided] and max value 1.

    If we expand ([(z_i).T @ z_j] - G_ij)^2 we get three components:
        - The similarity energy:
            sum([(z_i).T @ z_j]^2) influenced by the activation given by
            samples
        - Cross:
            -2 * sum([(z_i).T @ z_j] @ G_ij) how strongly the activations are aligned
            with the expected similarities
        - Gaussian sum:
            sum(G_ij^2) the squared sum of all the gaussian components (this is a
            constant and can be precomputed).

    This kind of calculus can be very expensive. Taking as example the "down_proj" layer
    of LLama we have 14.336 neurons organized in a 112x128 topographic 2D sheet.
    This creates 102.753.280 unique pairs that the loss needs to calculate for every
    element forward pass making the time complexity O(N^2 T) (with T #examples)

    The optimization can be split in several components:
        - Similarity energy optimization:
            Given z the subject matrix the cosine product can be achieved calculating
            the dot product between the matrix and its transposed: z @ z.T
            Speaking about shapes this would be a 14.336xN @ Nx14.336 product.
            Since we're interested to the sum of the squared entries we can use
            a linear algebra identity:
                            ||z @ z.T||^2 = ||z.T @ z||^2
            This will let us use the second term of the equation calculating a
            Nx14.336 @ 14.336xN = NxN product instead of a 14.336x14.336
    """

    @staticmethod
    def forward(
        ctx,
        rows,
        coors,
        sigma,
        chunk_size,
        sheet_shape):

        n = rows.shape[0]
        pair_count = n * (n - 1) // 2

        height, width = sheet_shape

        # 3. gaussian_sum is the squared sum of the expected similarities over unique
        #    neuron pairs
        kh, kw, gaussian_sum = GaussianCosineLoss.calculate_sheet_kernels(
            height, width,
            sigma,
            rows.device,
            rows.dtype
        )

        cell = (coors[:, 0] * width + coors[:, 1]).to(rows.device)
        z = rows.index_select(0, cell.argsort())

        # 1. Sum squared similarities over unique neuron pairs
        # This is the (z_ij).T @ z_ij result
        gram = z.T @ z
        # This gives the diagonal component of the z matrix
        row_norm_square = z.square().sum(dim=1, keepdim=True)
        similarity_sum = gram.square().sum() - row_norm_square.square().sum()

        # 2. Compare each neuron with the Gaussian-weighted responses of all the others
        neighbors = GaussianCosineLoss.gaussian_neighbors(z, kh, kw)
        cross = (z * neighbors).sum()

        # Normally it should be similarity_sum - 2*cross + gaussian_sum
        # However we want unique pairs. To achieve it we halve the result to remove
        # the duplicates contribution to the sums
        # Gaussian sum is already halved
        similarity_sum /= 2

        loss = (similarity_sum - cross + gaussian_sum) / pair_count

        # This is calculating the derivative of the loss function wrt z_i (the current
        # neuron)
        gradient = z @ gram - row_norm_square * z - neighbors
        gradient.mul_(4 / (n * (n - 1)))
        ctx.save_for_backward(gradient.index_select(0, cell))

        return loss

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_output, ) = grad_outputs
        (row_grad, ) = ctx.saved_tensors
        return grad_output * row_grad, None, None, None, None

    @staticmethod
    def similarity_energy(rows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # This is the (z_ij).T @ z_ij result
        gram = rows.T @ rows
        # This gives the diagonal component of the z matrix
        row_norm_square = rows.square().sum(dim=1)

        return gram.square().sum() - row_norm_square.square().sum(), gram

    @staticmethod
    def gaussian_neighbors(rows, kh, kw):
        height = kh.shape[0]
        width = kw.shape[0]

        # Shape of rows [neurons, motion_windows]
        activations = rows.shape[1]

        # KH contains the vertical kernel with all the possible similarity expectations
        # We need reshape to have only the columns available
        vertical_sum = kh @ rows.reshape(height, width * activations)
        vertical_sum = vertical_sum.reshape(height, width, activations)

        mixed_sum = kw @ vertical_sum

        # We need to remove similarities with same neurons
        return mixed_sum.reshape_as(rows) - rows

    @staticmethod
    @lru_cache(maxsize=16)
    def calculate_sheet_kernels(
        height: int,
        width: int,
        sigma: float,
        device: torch.device,
        dtype: torch.dtype):

        """
        This method is responsible for calculating all the possible values that
        the similarity could assume in the 2D topographic sheet.
        This will then be used as ground-truth to calculate the error of the neurons
        activations.
        To avoid quadratic complexity it doesn't calculate the gaussian function for every
        position in the sheet, instead it rely on its separability property.

        Given Δx and Δy the distances between 2 neurons on the grid, the expected
        similarity would be calculated as follows:
                    similarity = exp(-[(Δx² + Δy²) / 2σ²])
        This formula can be split in two components
                    similarity = exp(-(Δx² / 2σ²)) * exp(-(Δy² / 2σ²))
        Therefore since we rely on matrices calculus we can introduce the Kronecker
        product:
                    similarity = Kh kron_prod Kw
        where Kh (and Kw) are exp(-(Δ² / 2σ²))

        We can precompute these matrices just ones and share them with the same grid and
        σ values.

        The gaussian_sum is returned halved to remove the duplicates contribution
        """
        kh = GaussianCosineLoss._generate_gaussian_axis(height, sigma, device, dtype)
        kw = GaussianCosineLoss._generate_gaussian_axis(width, sigma, device, dtype)

        h_off = kh.square().fill_diagonal_(0).sum()
        w_off = kw.square().fill_diagonal_(0).sum()

        gaussian_sum = width * h_off + height * w_off + h_off * w_off
        return kh, kw, gaussian_sum / 2

    @staticmethod
    @lru_cache(maxsize=16)
    def _generate_gaussian_axis(
        size: int,
        sigma: float,
        device: torch.device,
        dtype: torch.dtype
    ):
        """
        Builds a lookup row for every possible distance between two neurons.
        Supposing that the loss needs the expected similarity for distance 3,
        it needs to look and the 3-th element (index = 2) of the array
        """
        positions = torch.arange(size, device=device, dtype=dtype)

        # This line creates a matrices of all the possible distances
        # None introduces a new dimension of size 1 so the substraction would be
        # between a [size, 1] and a [1, size] tensor.
        # The result is a [size, size] matrix. The abs will make each difference
        # a relative distance
        offsets = (positions[:, None] - positions[None, :]).abs()

        weights = torch.exp(
            -offsets.square() /
            GaussianCosineLoss.calculate_gaussian_denominator(sigma)
        )

        return weights

    @staticmethod
    @lru_cache(maxsize=3)
    def calculate_gaussian_denominator(sigma: float):
        return 2 * sigma ** 2

