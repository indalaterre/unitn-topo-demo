# Topo-DEMO

## Topographic LoRA loss

The spatial term adapts equations 1–3 of Sander and Hasson (2026),
*Similar Accuracy but Different Topographies under Cross-Entropy and Contrastive Learning*.
Each Llama MLP has a fixed, seeded 112 × 128 sheet. A cell holds the index
of a SwiGLU unit. Its gate and up rows share a position. The layout stores
neuron IDs in row-major grid order and never reorders model weights.

For each projection, average the unsquared Euclidean distance between each
row of the scaled LoRA update and its immediate horizontal, vertical and
diagonal neighbors. Average over neighbors of each neuron first, then over
neurons, projections and blocks. This changes the paper's sum over positions
to a mean. Down and attention adapters receive task gradients only.

Use the existing model, optimizer and Hydra config with prepared batches.

```python
from topo_demo.topography import TopographicLoss
from topo_demo.train import train_step

topography = TopographicLoss(llama_model, **cfg.topography)
for batch in batches:
    metrics = train_step(llama_model, optimizer, batch, topography)

diagnostics = topography.diagnostics(llama_model)
```

Provide input IDs or input embeddings, an attention mask and aligned causal
LM labels. Use -100 for prompt, motion and padding positions. The helper
performs the backward pass and optimizer step for a single device, one
unscaled batch and the default PEFT adapter. The returned metrics are detached.
Save and restore `topography.state_dict()` alongside model and optimizer state.

The coefficient tracks the ratio of gradient norms across all trainable
LoRA parameters, multiplied by rho. Its EMA starts at zero and skips updates
when the spatial gradient vanishes. The default rho of 0.04 is a starting
point. Setting rho to zero disables the spatial calculation and reports zero
for its contribution. Use `topography.diagnostics(model)` for either run.
Check that neighbor cosine similarity rises above the shuffled expectation
while mean update norms and held-out caption quality remain healthy.

Run the CPU checks from the project root with
`PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v`.
