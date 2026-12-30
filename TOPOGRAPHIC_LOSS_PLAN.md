# Topo-DEMO · Topographic loss plan

**Research question.** When Llama learns to describe human motion, do spatially neighboring MLP neurons learn similar LoRA updates? Do those neurons also respond similarly to held-out motions while preserving caption quality?

Start with a single projection on a 3 × 3 sheet. Verify the result by hand before extending the loss to all 32 Transformer blocks.

## 1. Decide what occupies a position

Each cell represents one intermediate neuron in a Llama MLP. For a given token, neuron $i$ multiplies the output of gate row $i$ after SiLU by the output of up row $i$. Down column $i$ then distributes that scalar to the residual stream.

| Component | Role in the experiment |
|---|---|
| Gate and up projections | Compare incoming adaptation rows separately, using the same neuron positions |
| Down projection | Carries outgoing connections and receives only the language task gradient |
| Attention projections | Receive only the language task gradient |
| LoRA rank of 128 | Number of shared basis directions per projection |

For each block $\ell$ and projection $P$ in the set of gate and up projections, define the weight vector of interest as

$$
w_i^{\ell,P}=\Delta W_{i,:}^{\ell,P}
=\frac{\alpha}{r}B_{i,:}^{\ell,P}A^{\ell,P}.
$$

Here $r=128$, $\alpha=256$, and each vector has 4,096 entries. Measuring the product keeps the result unchanged under a change of basis in the LoRA factors. The direct claim concerns the learned update. The frozen weights also contribute to the neuron's response, so functional organization needs a separate test.

## 2. Define the neighborhood

- [ ] Assign the 14,336 neurons in each block to a 112 × 128 sheet using a fixed random permutation. Start with seed 42 and draw a separate permutation for each block.
- [ ] Save the assignments and reuse them throughout training, evaluation and checkpoint recovery. The assignment changes how distances are measured without reordering model weights.
- [ ] Connect each cell to its horizontal, vertical and diagonal neighbors within the same block. Stop at the sheet boundary. There is no wraparound or cross-block comparison.

For positions $p_i=(x_i,y_i)$, the Moore neighborhood is

$$
\mathcal N_\ell(i)=\{j:\max(|x_i-x_j|,|y_i-y_j|)=1\}.
$$

**Check.** A corner has 3 neighbors, a noncorner edge has 5, and an interior cell has 8. The full sheet has 56,626 unique undirected pairs.

## 3. Calculate the spatial loss

Use the **unsquared Euclidean distance** between incoming update vectors. Average over each neuron's neighbors first. Then average equally over neurons, projections and blocks.

$$
\mathcal L_{\mathrm{topo}} =
\frac{1}{2LN}
\sum_{\ell=1}^{L}
\sum_{P\in\{\mathrm{gate},\mathrm{up}\}}
\sum_{i=1}^{N}
\frac{1}{|\mathcal N_\ell(i)|}
\sum_{j\in\mathcal N_\ell(i)}
\left\|w_i^{\ell,P}-w_j^{\ell,P}\right\|_2 ,
\qquad L=32,\quad N=14{,}336.
$$

The order of averaging gives every neuron equal weight. If counting each undirected pair once, give it the combined weight $1/|\mathcal N_\ell(i)|+1/|\mathcal N_\ell(j)|$ before dividing by $N$.

**Hand calculation for one projection.** On a 3 × 3 sheet, give the center the vector $(3,4)$ and all other cells $(0,0)$. Every pair touching the center has distance 5. The center's local loss is 5, each corner's is $5/3$, and each remaining cell's is 1. The sheet mean must be $(5+4\cdot5/3+4\cdot1)/9=47/27$.

**Scaling up.** Once the small example works, use $G=AA^\top$ and $u=B_{i,:}-B_{j,:}$. The same distance is $(\alpha/r)\sqrt{uGu^\top}$. This needs only a 128 × 128 Gram matrix per projection. Verify both the distances and gradients against the direct product on a small example.

## 4. Balance the two objectives

Use next-token cross-entropy on the assistant's reference caption. Exclude prompt, motion and padding positions from the prediction targets. Verify that labels, attention masks and embeddings agree in sequence length after inserting the motion tokens.

Measure both gradient norms over the same set $\theta$ of all trainable LoRA parameters. Parameters untouched by the spatial term contribute zero to its gradient. Before clipping or applying the optimizer, calculate

$$
\lambda_t^*=\rho\,
\frac{\|\nabla_\theta\mathcal L_{\mathrm{LLM}}\|_2}
{\|\nabla_\theta\mathcal L_{\mathrm{topo}}\|_2+\epsilon},
\qquad
\hat\lambda_t=0.9\hat\lambda_{t-1}+0.1\lambda_t^* .
$$

$$
\boxed{\mathcal L_{\mathrm{total}} =
\mathcal L_{\mathrm{LLM}}+\hat\lambda_t\,\mathcal L_{\mathrm{topo}}}
$$

- [ ] Start with $\rho=0.04$, $\epsilon=10^{-8}$ and $\hat\lambda_0=0$. Treat the coefficient as constant during differentiation. Save its moving average with the checkpoint.
- [ ] At zero initialization, identical update rows have distance zero. Choose a zero subgradient there. Keep the previous coefficient whenever the spatial gradient norm is zero so the first task update can establish meaningful differences.
- [ ] Log both gradient norms, both losses, the coefficient and the achieved gradient ratio. A target of 0.04 means roughly 4% of the task gradient norm after smoothing. The actual ratio can vary.

## 5. Validate before a full run

| Check | Expected outcome |
|---|---|
| All update rows are identical | Zero spatial loss and finite gradients |
| All update vectors shrink by half | Spatial loss halves and nonzero row directions stay unchanged |
| Spatial strength is zero | Same gradients as ordinary LoRA under matched conditions |
| Restore a checkpoint | Same sheet assignments and moving average |
| Shuffle the positions of a deliberately smooth sheet | Local similarity falls on average |

## 6. Decide whether the result supports the hypothesis

Compare $\rho\in\{0,0.008,0.04,0.2\}$ with matched data splits, initialization, training budget and dropout. Repeat across seeds. Set the acceptable change in validation caption loss before comparing runs. Choose the coefficient on validation data and reserve the test split for final evaluation.

| Question | Measurement |
|---|---|
| Are the updates simply shrinking? | Track mean update row norm alongside spatial loss for each projection. |
| Do neighboring rows align? | Subtract mean cosine similarity under shuffled positions from the observed neighbor mean. Track zero rows separately. |
| Do neurons respond similarly? | For each held-out motion, average each post-gating MLP activation over valid motion positions. Correlate neuron responses across clips and compare neighbors with shuffled positions. |
| Is motion understanding preserved? | Compare held-out caption loss and inspect matched captions for actions, body parts and temporal order. |

**Interpretation.** If spatial loss falls while update norms shrink and the cosine gap stays flat, the result is consistent with shrinkage. If the weight gap grows but activation correlations do not, report evidence for organization of the adapters only. A claim about functional topography requires the held-out activation test.

## Source and adaptations

Gerrit Sander and Uri Hasson (2026), *Similar Accuracy but Different Topographies under Cross-Entropy and Contrastive Learning*, p. 3, Eqs. 1–3, and discussion on p. 7. The paper motivates the Moore neighborhood, local Euclidean distance, gradient matching and the check for norm shrinkage.

The original experiment used a 16 × 16 embedding sheet and summed local losses over neurons. This project uses effective LoRA updates, averages over neurons and shares a sheet between the two incoming projections in each block. These choices and the starting strength are hypotheses to test on CompMo.
