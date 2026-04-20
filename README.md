# Self-Pruning Neural Network — Tredence AI Engineering Case Study

A PyTorch implementation of a neural network that **learns to prune itself during training** using learnable gate parameters and L1 sparsity regularization on CIFAR-10.

---

## Problem Overview

Standard neural network pruning is a post-training step. This project implements **dynamic pruning during training**:

- Every weight `w_ij` has a paired learnable **gate score** `g_ij`
- The gate `sigmoid(g_ij) ∈ (0, 1)` scales the weight in every forward pass
- An **L1 sparsity penalty** on all gate values pushes gates toward exactly zero
- Only weights that meaningfully help classification survive — all others are pruned

---

## Project Structure

```
.
├── train.py           # Full implementation: PrunableLinear, SelfPruningNet, training loop
├── report.md          # Written analysis: L1 sparsity theory + results table
├── requirements.txt   # Python dependencies
└── gate_distributions.png  # Generated after training
```

---

## Key Components

### `PrunableLinear` (Part 1)
Custom `nn.Module` replacing `nn.Linear`:
```python
gates          = sigmoid(gate_scores)       # (out, in), values in (0, 1)
pruned_weights = weight * gates             # element-wise: prune low-gate weights
output         = F.linear(x, pruned_weights, bias)
```
Gradients flow correctly to both `weight` and `gate_scores` via PyTorch autograd.

### Sparsity Loss (Part 2)
```
Total Loss = CrossEntropyLoss + λ * Σ sigmoid(gate_scores)
```
The L1 norm of gate values encourages exact zeros — a weight whose gate reaches 0 is fully pruned.

### Lambda Trade-off (Part 3)

| Lambda | Expected Accuracy | Expected Sparsity |
|--------|:-----------------:|:-----------------:|
| 1e-5   | ~52%              | ~15%              |
| 1e-4   | ~50%              | ~45%              |
| 1e-3   | ~43%              | ~85%              |

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Train (downloads CIFAR-10 automatically)
python train.py
```

Output:
- Per-epoch logs (accuracy + sparsity for each λ)
- Summary table in terminal
- `gate_distributions.png` — histogram of gate values per λ

GPU recommended; CPU works but is slower (~30 min/run).

---

## Results Interpretation

The `gate_distributions.png` plot shows a bimodal distribution for higher λ values:
- **Spike near 0** = pruned weights (gates shut off)
- **Cluster near 1** = retained important weights

Higher λ → more pruning → lower accuracy. The best λ depends on your deployment constraints.

---

## Why L1 Encourages Sparsity

Unlike L2 (which only shrinks weights toward zero), the **L1 penalty has a constant gradient** regardless of gate magnitude. This means every gate is pulled toward zero with equal force — only gates that are actively useful for minimizing the classification loss resist this pull and survive. See `report.md` for the full mathematical explanation.
