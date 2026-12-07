import torch
from torch import nn

class EnvEncoder(nn.Module):
    def __init__(self, kdim, hdim, dropout=0.20):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(kdim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, hdim),
            nn.LayerNorm(hdim),
            nn.GELU(),
        )

    def forward(self, et):
        return self.encoder(et)

class LambdaGenerator(nn.Module):
    def __init__(self, hdim, nspecies, rank, lambda_clip=2.0):
        super().__init__()
        self.nspecies = nspecies
        self.rank = rank
        self.lambda_clip = lambda_clip
        self.uhead = nn.utils.spectral_norm(nn.Linear(hdim, nspecies * rank))
        self.vhead = nn.utils.spectral_norm(nn.Linear(hdim, nspecies * rank))
        self.register_buffer("diagonal_mask", 1.0 - torch.eye(nspecies))

    def forward(self, h):
        b = h.shape[0]
        u = self.uhead(h).view(b, self.nspecies, self.rank)
        v = self.vhead(h).view(b, self.nspecies, self.rank)
        lam = torch.bmm(u, v.transpose(1, 2))
        lam = lam * self.diagonal_mask
        return lam.clamp(min=-self.lambda_clip, max=self.lambda_clip)

class ReplicatorForward(nn.Module):
    def __init__(self, n_euler_steps, mut_ref, mu_min, mu_max, eps=1e-8):
        super().__init__()
        self.n_euler_steps = n_euler_steps
        self.mut_ref = mut_ref
        self.mu_min = mu_min
        self.mu_max = mu_max
        self.eps = eps

    @staticmethod
    def compute_Q(z, lam):
        return torch.einsum("bi,bij,bj->b", z, lam, z)

    @staticmethod
    def compute_Lz(z, lam):
        return torch.bmm(lam, z.unsqueeze(2)).squeeze(2)

    def simplex_project(self, candidate, fallback):
        candidate = candidate.clamp_min(0.0)
        row_sum = candidate.sum(dim=1, keepdim=True)
        invalid = (
            ~torch.isfinite(candidate).all(dim=1)
            | (row_sum.squeeze(1) <= self.eps)
        )
        projected = candidate / row_sum.clamp_min(self.eps)
        if invalid.any():
            projected[invalid] = fallback[invalid]
        return projected

    def forward(self, zt, lam, deltat, mut):
        q_t = self.compute_Q(zt, lam)
        z = zt.clone()
        dt = deltat / self.n_euler_steps
        mu = (mut / self.mut_ref).clamp(self.mu_min, self.mu_max).unsqueeze(1)

        for _ in range(self.n_euler_steps):
            q_current = self.compute_Q(z, lam)
            lz = self.compute_Lz(z, lam)
            dz_dt = mu * z * (lz - q_current.unsqueeze(1))
            z = self.simplex_project(z + dt.unsqueeze(1) * dz_dt, z)

        return z, q_t
