import torch
from torch import nn
from torch.nn import functional as F


def nb_log_prob(x, mu, theta):
    """Negative binomial log likelihood, parameterized by mean and dispersion."""
    mu = mu.clamp_min(1e-8)
    theta = theta.clamp_min(1e-8)
    log_total = (mu + theta).log()
    return (torch.lgamma(x + theta) - torch.lgamma(theta)
            - torch.lgamma(x + 1) + theta * (theta.log() - log_total)
            + x * (mu.log() - log_total))


class CountVAE(nn.Module):
    def __init__(self, n_genes, hidden=128, latent=10, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_genes, hidden), nn.LayerNorm(hidden),
                                     nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, hidden), nn.GELU())
        self.loc = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.LayerNorm(hidden),
                                     nn.GELU(), nn.Linear(hidden, n_genes))
        self.raw_dispersion = nn.Parameter(torch.zeros(n_genes))

    def encode(self, x):
        library = x.sum(-1, keepdim=True).clamp_min(1)
        h = self.encoder(torch.log1p(1e4 * x / library))
        return self.loc(h), self.logvar(h).clamp(-12, 8)

    def decode(self, z, library):
        mu = self.decoder(z).softmax(-1) * library
        return mu, F.softplus(self.raw_dispersion) + 1e-4

    def forward(self, x, sample=True):
        loc, logvar = self.encode(x)
        z = loc + torch.randn_like(loc) * (0.5 * logvar).exp() if sample else loc
        mu, theta = self.decode(z, x.sum(-1, keepdim=True))
        return mu, theta, loc, logvar


def loss_terms(x, outputs):
    mu, theta, loc, logvar = outputs
    reconstruction = -nb_log_prob(x, mu, theta).sum(-1)
    kl = 0.5 * (loc.square() + logvar.exp() - 1 - logvar).sum(-1)
    return reconstruction, kl
