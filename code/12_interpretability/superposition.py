"""Toy model of superposition (Elhage et al., 2022, "Toy Models of Superposition").

n sparse input features are squeezed through m < n hidden dimensions and reconstructed:
    h = W x,   x_hat = ReLU(W^T h + b)
Feature i has importance 0.9^i in the loss. Each feature is zero with probability S
(the sparsity) and otherwise uniform in [0, 1].

When features are dense the model keeps the m most important features and drops the rest,
like PCA. When features are sparse it stores more features than it has dimensions, at
the cost of interference between them, because two sparse features are rarely active at
once. This is why single neurons in real models respond to several unrelated things.
"""
import numpy as np
import torch

torch.set_num_threads(4)


def train(n=20, m=5, sparsity=0.0, steps=6000, batch=1024, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.nn.Parameter(torch.randn(m, n, generator=g) * 0.3)
    b = torch.nn.Parameter(torch.zeros(n))
    importance = 0.9 ** torch.arange(n, dtype=torch.float32)
    opt = torch.optim.AdamW([W, b], lr=3e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.enable_grad():                    # gpt2_utils.load() turns gradients off globally
        for _ in range(steps):
            x = torch.rand(batch, n, generator=g)
            x = x * (torch.rand(batch, n, generator=g) >= sparsity)
            x_hat = torch.relu(x @ W.T @ W + b)
            loss = (importance * (x - x_hat) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return W.detach(), b.detach(), loss.item()


def describe(W):
    """How many features get their own direction, and how much they overlap."""
    norms = W.norm(dim=0)                                   # length of each feature's direction
    represented = (norms > 0.5).sum().item()
    unit = W / norms.clamp(min=1e-8)
    cos = unit.T @ unit
    cos.fill_diagonal_(0)
    rep = norms > 0.5
    sub = cos[rep][:, rep]
    antipodal = int((sub < -0.95).sum().item() // 2)             # pairs stored as w and -w
    sub = sub.masked_fill(sub < -0.95, 0)
    interference = sub.abs().max().item() if represented > 1 else 0.0
    return represented, antipodal, interference, norms


if __name__ == "__main__":
    n, m = 20, 5
    print(f"{n} features, {m} hidden dimensions\n")
    print(f"{'P(feature is zero)':>19}{'features stored':>17}{'antipodal pairs':>17}{'other max |cos|':>17}{'loss':>10}")
    results = {}
    for s in [0.0, 0.7, 0.9, 0.97, 0.99]:
        W, b, loss = train(n, m, s)
        k, pairs, inter, norms = describe(W)
        results[s] = norms
        print(f"{s:>19.2f}{k:>17}{pairs:>17}{inter:>17.2f}{loss:>10.5f}")

    print("\nLength of each feature's direction (1 = fully stored, 0 = dropped), most important first")
    for s in [0.0, 0.99]:
        print(f"  S={s:<5}", " ".join(f"{v:.1f}" for v in results[s].tolist()))

    # Five features in a 2-D hidden space: the picture from the paper, as numbers.
    W, _, _ = train(n=5, m=2, sparsity=0.9, steps=6000)
    angles = np.degrees(np.arctan2(W[1].numpy(), W[0].numpy())) % 360
    print("\n5 features in 2 dimensions at S=0.9: angle of each feature's direction")
    print("  ", ", ".join(f"{a:.0f}°" for a in sorted(angles)),
          "(five directions about 72° apart form a pentagon)")
