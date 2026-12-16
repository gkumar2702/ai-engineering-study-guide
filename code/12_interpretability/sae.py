"""Sparse autoencoders (SAEs): recovering features stored in superposition.

Real activations have no answer key, so this uses synthetic activations where we know the
features: 256 ground-truth feature directions in a 32-dimensional space (8 times more
features than dimensions), each active on about 2% of examples with a random magnitude.
An activation is the sum of its active features' directions plus a little noise.

An SAE maps an activation to a wider, sparse code and back:
    f = ReLU(W_enc (x - b_dec) + b_enc)       x_hat = W_dec f + b_dec
trained on reconstruction error plus a sparsity penalty. Two variants:
  - L1 penalty on f (Towards Monosemanticity, Bricken et al. 2023)
  - TopK: keep only the k largest entries of f (Gao et al. 2024, OpenAI)

A learned latent "recovers" a true feature if its decoder direction has cosine
similarity above 0.9 with it. We also count dead latents (never active) and measure
reconstruction quality as the fraction of variance explained.
"""
import torch

torch.set_num_threads(4)
D, N_TRUE, P_ACTIVE = 32, 256, 0.02


def make_features(seed=0):
    g = torch.Generator().manual_seed(seed)
    F = torch.randn(N_TRUE, D, generator=g)
    return F / F.norm(dim=1, keepdim=True), g


def sample(F, g, batch):
    active = torch.rand(batch, N_TRUE, generator=g) < P_ACTIVE
    mags = torch.rand(batch, N_TRUE, generator=g) * 1.5 + 0.5
    codes = active * mags
    return codes @ F + 0.01 * torch.randn(batch, D, generator=g), codes


class SAE(torch.nn.Module):
    def __init__(self, d, width, k=None, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W_dec = torch.nn.Parameter(torch.randn(width, d, generator=g) / d ** 0.5)
        self.W_enc = torch.nn.Parameter(self.W_dec.data.T.clone())   # tied initialisation
        self.b_enc = torch.nn.Parameter(torch.zeros(width))
        self.b_dec = torch.nn.Parameter(torch.zeros(d))
        self.k = k

    def encode(self, x):
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        if self.k is None:
            return torch.relu(pre)
        top = torch.topk(pre, self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, top.indices, torch.relu(top.values))

    def forward(self, x):
        f = self.encode(x)
        return f @ self.W_dec + self.b_dec, f


def train_sae(F, width=512, l1=None, k=None, steps=2500, batch=1024, seed=0):
    g = torch.Generator().manual_seed(seed + 1)
    sae = SAE(D, width, k=k, seed=seed)
    opt = torch.optim.Adam(sae.parameters(), lr=2e-3)
    with torch.enable_grad():                    # gpt2_utils.load() turns gradients off globally
        for _ in range(steps):
            x, _ = sample(F, g, batch)
            x_hat, f = sae(x)
            loss = ((x - x_hat) ** 2).sum(-1).mean()
            if l1 is not None:
                loss = loss + l1 * (f * sae.W_dec.norm(dim=1)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return sae


@torch.no_grad()
def evaluate(sae, F, seed=99):
    g = torch.Generator().manual_seed(seed)
    x, _ = sample(F, g, 20000)
    x_hat, f = sae(x)
    fve = 1 - ((x - x_hat) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
    l0 = (f > 0).float().sum(-1).mean().item()
    l0_big = (f > 0.1).float().sum(-1).mean().item()             # ignoring tiny activations
    dead = ((f > 0).sum(0) == 0).float().mean().item()
    dec = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
    cos = F @ dec.T                                     # true features x latents
    recovered = (cos.max(dim=1).values > 0.9).float().mean().item()
    return {"fve": fve.item(), "l0": l0, "l0_big": l0_big, "dead": dead, "recovered": recovered}


if __name__ == "__main__":
    F, g = make_features()
    x, codes = sample(F, g, 20000)
    print(f"{N_TRUE} true features in {D} dimensions; on average "
          f"{(codes > 0).float().sum(-1).mean():.1f} active per example\n")

    # Baseline: do the model's own dimensions (the "neurons") line up with features?
    best = (F.abs().max(dim=1).values > 0.9).float().mean().item()
    print(f"Neuron basis: {best:.0%} of true features line up with a single dimension\n")

    print(f"{'SAE (512 latents)':<22}{'variance explained':>19}{'L0':>7}{'L0 > 0.1':>10}{'dead':>7}{'features recovered':>20}")
    runs = [("L1, coefficient 0.1", dict(l1=0.1)), ("L1, coefficient 0.5", dict(l1=0.5)),
            ("L1, coefficient 2", dict(l1=2.0)), ("TopK, k=5", dict(k=5)), ("TopK, k=20", dict(k=20)),
            ("TopK k=5, 128 latents", dict(k=5, width=128))]
    for name, kw in runs:
        r = evaluate(train_sae(F, **kw), F)
        print(f"{name:<22}{r['fve']:>19.1%}{r['l0']:>7.1f}{r['l0_big']:>10.1f}{r['dead']:>7.0%}{r['recovered']:>20.0%}")
