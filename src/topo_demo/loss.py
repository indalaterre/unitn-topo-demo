import torch

from topo_demo.topography import block_norm, GaussianCosineLoss


def build_activation_losses(
    response_vectors,
    topology,
    chunk_size=2048
):

    if set(response_vectors) != set(topology):
        raise ValueError("Captured activations and topology differ")

    if chunk_size < 1:
        raise ValueError("Chunk size must be positive")

    for name, vectors in response_vectors.items():
        state = topology[name]

        if vectors.ndim != 2 or state["coords"].shape != (vectors.shape[0], 2):
            raise ValueError(f"Invalid response dimension for {name}")

        dtype = (
            torch.float64
            if vectors.dtype == torch.float64 else torch.float32
        )

        with torch.autocast(device_type=vectors.device.type, enabled=False):
            values = vectors.to(dtype=dtype)
            if values.shape[1] < 2:
                # Insufficient observations for a response profile
                loss = values.sum() * 0
                response_norm = values.new_zeros(())
            else:
                response_norm = values.detach().norm(dim=1).mean()
                rows = torch.nn.functional.normalize(
                    values,
                    p=2, dim=1, eps=1e-8
                )

                loss = GaussianCosineLoss.apply(
                    rows,
                    state["coords"].to(rows.device),
                    state["sigma"],
                    chunk_size,
                    state["shape"]
                )

        yield name, loss, response_norm

def activation_joint_backward(
    task_loss,
    topo_losses_fn,
    parameters,
    weights,
    module_groups,
    topo_coefficients_optimizer
):

    parameters = tuple(parameters)
    module_names = tuple(module_groups)

    if not parameters or len({id(p) for p in parameters}) != len(parameters):
        raise ValueError("Expected nonempty, disjoint parameters")

    if not module_names or weights.coefficients.numel() != len(module_names):
        raise ValueError("Expected one coefficient per projection")

    ## IMPORTANT: Topographic gradients must be calculated before the task ones
    gradients, losses, norms = {}, {}, {}
    if weights.rho != 0:
        for name, loss, response_norm in topo_losses_fn():
            if name not in module_groups or name in losses:
                raise ValueError(f"Unexpected or duplicate projection: {name}")

            losses[name] = loss
            norms[name] = response_norm
            gradients[name] = torch.autograd.grad(
                loss,
                module_groups[name],
                retain_graph=True
            )

        if set(losses) != set(module_groups):
            raise ValueError("Missing activation losses")
    else:
        weights.steps.add_(1)

    # Computing the task gradients
    task_loss.backward()
    task_norms = torch.stack([
        block_norm(
            [p.grad for p in module_groups[name]],
            module_groups[name][0]
        )
        for name in module_names
    ])

    zero = torch.zeros_like(task_norms)

    if weights.rho == 0:
        return {
            "topo_mean": None,
            "response_norm_mean": None,
            "weighted_topo": 0.0,
            "task_norms": task_norms,
            "topo_norms": zero,
            "ratios": zero,
            "lambdas": zero,
        }

    topo_norms = torch.stack(
        [
            block_norm(gradients[name], module_groups[name][0])
            for name in module_names
        ]
    )

    applied = weights.update(task_norms, topo_norms, topo_coefficients_optimizer)

    with torch.no_grad():
        for name, coefficient in zip(
                module_names, applied, strict=True
        ):

            for parameter, gradient in zip(
                module_groups[name], gradients[name], strict=True
            ):
                if gradient is not None:
                    if parameter.grad is None:
                        parameter.grad = gradient * coefficient
                    else:
                        parameter.grad.add_(gradient, alpha=coefficient)

    values = torch.stack([losses[name] for name in module_names])

    topo_mean = values.mean().item()
    norm_mean = torch.stack([norms[name] for name in module_names]).mean().item()
    weighted_topo = (applied * values).sum().item()

    return {
        "names": module_names,
        "topo_mean": topo_mean,
        "response_norm_mean": norm_mean,
        "weighted_topo": weighted_topo,
        "task_norms": task_norms,
        "topo_norms": topo_norms,
        "ratios": applied * topo_norms / (task_norms + weights.eps),
        "lambdas": applied,
    }