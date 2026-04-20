"""
Self-Pruning Neural Network for CIFAR-10
=========================================
Tredence AI Engineering Internship Case Study

This script implements a feed-forward neural network that learns to prune
itself during training using learnable gate parameters and L1 sparsity regularization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
# PART 1: PrunableLinear Layer
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A custom linear layer augmented with learnable gate parameters.

    For every weight w_ij there is a corresponding gate_score g_ij (same shape).
    The gate is obtained via sigmoid:  gate_ij = sigmoid(g_ij)  in (0, 1).

    Forward pass:
        pruned_weight = weight * sigmoid(gate_scores)   # element-wise
        output        = pruned_weight @ x.T + bias      # standard affine op

    When gate -> 0 the corresponding weight is effectively removed (pruned).
    Gradients flow correctly through both `weight` and `gate_scores` because
    all operations (sigmoid, multiply, F.linear) are differentiable in PyTorch.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard parameters (same as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Learnable gate scores — same shape as weight.
        # Initialised to 0 so starting gates are ~0.5 (uninformative prior).
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        nn.init.kaiming_uniform_(self.weight, a=0.01)  # He init for ReLU nets

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates          = torch.sigmoid(self.gate_scores)        # (out, in), in (0,1)
        pruned_weights = self.weight * gates                    # element-wise prune
        return F.linear(x, pruned_weights, self.bias)           # y = x W^T + b

    # ── helpers ──────────────────────────────────────────────────────────────

    def get_gates(self) -> torch.Tensor:
        """Current gate values, detached (for evaluation/plotting)."""
        return torch.sigmoid(self.gate_scores).detach()

    def layer_sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of this layer's weights that are pruned (gate < threshold)."""
        gates = self.get_gates()
        return (gates < threshold).float().mean().item()


# ─────────────────────────────────────────────────────────────────────────────
# Network Definition
# ─────────────────────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feed-forward classifier on CIFAR-10 built entirely from PrunableLinear layers.
    Architecture: 3072 -> 1024 -> 512 -> 256 -> 10
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            PrunableLinear(3072, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),

            PrunableLinear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),

            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten: (B,3,32,32) -> (B,3072)
        return self.net(x)

    # ── sparsity helpers ──────────────────────────────────────────────────────

    def prunable_layers(self):
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m

    def sparsity_loss(self) -> torch.Tensor:
        """
        PART 2 — Sparsity regularisation term.

        SparsityLoss = sum of all gate values across every PrunableLinear layer.

        Using the L1 norm of the gates (which are always positive after sigmoid)
        penalises having many active (non-zero) gates, driving the optimiser to
        push gate values toward 0 to reduce this loss.
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in self.prunable_layers():
            total = total + torch.sigmoid(layer.gate_scores).sum()
        return total

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Network-wide fraction of pruned weights."""
        pruned = total = 0
        for layer in self.prunable_layers():
            g = layer.get_gates()
            pruned += (g < threshold).sum().item()
            total  += g.numel()
        return pruned / total if total > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Flat array of all gate values (for plotting)."""
        return np.concatenate([
            layer.get_gates().cpu().numpy().ravel()
            for layer in self.prunable_layers()
        ])


# ─────────────────────────────────────────────────────────────────────────────
# PART 3: Data, Training Loop, Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def get_data_loaders(batch_size: int = 256):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR10('./data', train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10('./data', train=False, download=True, transform=test_tf)

    kw = dict(num_workers=2, pin_memory=True)
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **kw),
            DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **kw))


def train_one_epoch(model, loader, optimizer, device, lam: float):
    """One training epoch. Returns (total_loss, cls_loss, sparsity_loss) averages."""
    model.train()
    t_sum = c_sum = s_sum = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits      = model(images)
        cls_loss    = F.cross_entropy(logits, labels)
        sparse_loss = model.sparsity_loss()
        loss        = cls_loss + lam * sparse_loss
        loss.backward()
        optimizer.step()
        t_sum += loss.item()
        c_sum += cls_loss.item()
        s_sum += sparse_loss.item()
    n = len(loader)
    return t_sum / n, c_sum / n, s_sum / n


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return correct / total


def run_experiment(lam, train_loader, test_loader, device, epochs=30, lr=1e-3):
    """Full train + eval run for one lambda value."""
    print(f"\n{'='*60}")
    print(f"  lambda = {lam}   |   epochs = {epochs}")
    print(f"{'='*60}")

    model     = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        t, c, s = train_one_epoch(model, train_loader, optimizer, device, lam)
        scheduler.step()
        if epoch == 1 or epoch % 5 == 0:
            acc  = evaluate(model, test_loader, device)
            sp   = model.overall_sparsity()
            print(f"  Epoch {epoch:>3}/{epochs}  total={t:.4f}  cls={c:.4f}  "
                  f"spr={s:.2f}  |  acc={acc*100:.2f}%  sparsity={sp*100:.1f}%")

    acc = evaluate(model, test_loader, device)
    sp  = model.overall_sparsity()
    print(f"\n  FINAL  acc={acc*100:.2f}%  sparsity={sp*100:.1f}%")

    return dict(lam=lam, accuracy=acc, sparsity=sp,
                gates=model.all_gate_values(), model=model)


# ─────────────────────────────────────────────────────────────────────────────
# Reporting & Plotting
# ─────────────────────────────────────────────────────────────────────────────

def print_table(results):
    print("\n" + "="*52)
    print("  Lambda         Test Accuracy    Sparsity (%)")
    print("  " + "-"*48)
    for r in results:
        print(f"  {r['lam']:<14} {r['accuracy']*100:>12.2f}%   {r['sparsity']*100:>10.1f}%")
    print("="*52)


def plot_gates(results, path="gate_distributions.png"):
    n    = len(results)
    cols = ['#2196F3', '#FF5722', '#4CAF50']
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1:
        axes = [axes]
    for ax, r, c in zip(axes, results, cols):
        ax.hist(r['gates'], bins=80, color=c, alpha=0.8, edgecolor='white', lw=0.3)
        ax.axvline(0.01, color='red', ls='--', lw=1.2, label='threshold=0.01')
        ax.set_title(f"lambda={r['lam']}\nAcc={r['accuracy']*100:.1f}%  "
                     f"Sparsity={r['sparsity']*100:.1f}%", fontweight='bold')
        ax.set_xlabel("Gate Value")
        ax.set_ylabel("Count")
        ax.set_xlim(-0.02, 1.02)
        ax.grid(axis='y', alpha=0.3)
        ax.legend()
    fig.suptitle("Self-Pruning NN — Gate Value Distributions", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Plot saved -> {path}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    torch.manual_seed(42)
    np.random.seed(42)

    train_loader, test_loader = get_data_loaders()

    lambdas = [1e-5, 1e-4, 1e-3]   # low / medium / high sparsity pressure
    epochs  = 30

    results = [run_experiment(lam, train_loader, test_loader, device, epochs)
               for lam in lambdas]

    print_table(results)
    plot_gates(results)


if __name__ == "__main__":
    main()
