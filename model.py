"""Environment-dependent replicator dynamics on the species simplex."""
import torch
from torch import nn

N, K, RANK = 171, 15, 16
GAMMA, ALPHA, BETA = 3, .25, .001
MUTREF = 4.330733340286331

class FishModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(K,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.2),
            nn.Linear(64,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.2),
            nn.Linear(128,256),nn.LayerNorm(256),nn.GELU())
        self.uhead = nn.utils.spectral_norm(nn.Linear(256,N*RANK))
        self.vhead = nn.utils.spectral_norm(nn.Linear(256,N*RANK))
        self.register_buffer("diag_mask",1-torch.eye(N))

    def payoff(self,e):
        h=self.encoder(e)
        u=self.uhead(h).reshape(-1,N,RANK)
        v=self.vhead(h).reshape(-1,N,RANK)
        return (torch.bmm(u,v.transpose(1,2))*self.diag_mask).clamp(-2,2)

    @staticmethod
    def integrate(zt,lam,mut):
        """Integrate the relative-abundance dynamics for one annual interval.
        15 substeps, each of size clip(log1p(N)/MUTREF, .25, 2)/5.
        """
        def fitness(a):
            return torch.bmm(lam,a.unsqueeze(2)).squeeze(2)
        Qt=(zt*fitness(zt)).sum(1)
        zz=zt
        step=(mut/MUTREF).clamp(.25,2.)[:,None]/5
        for _ in range(5*GAMMA):
            f=fitness(zz); avg=(zz*f).sum(1,keepdim=True)
            cand=(zz+step*zz*(f-avg)).clamp_min(0.)
            s=cand.sum(1,keepdim=True)
            valid=torch.isfinite(cand).all(1,keepdim=True)&(s>1e-8)
            zz=torch.where(valid,cand/s.clamp_min(1e-8),zz)
        return zz,Qt

    def forward(self,e,zt,mut):
        lam=self.payoff(e)
        composition,q=self.integrate(zt,lam,mut)
        return composition,q,lam
