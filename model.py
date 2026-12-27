"""Inference-only environment-dependent phylogenetic replicator dynamics."""
import numpy as np
from scipy.special import erf
N=171; K=30; RANK=16

class FishModel:
    def __init__(self,weights,H,mutref):
        with np.load(weights,allow_pickle=False) as f:self.p={k:f[k] for k in f.files}
        self.H=np.asarray(H,dtype=np.float32);self.mutref=float(mutref)
        if self.H.shape!=(N,N) or not np.isfinite(self.H).all() or not np.allclose(self.H.diagonal(),0) or not np.allclose(self.H.sum(1),0,atol=1e-5) or not np.isfinite(self.mutref) or self.mutref<=0:raise ValueError('invalid phylogenetic basis or time scale')
        self.hnorm=np.square(self.H).sum()
        if self.hnorm<=0:raise ValueError('zero phylogenetic basis')
        if self.p['beta_w'].shape!=(K,) or any(not np.isfinite(v).all() for v in self.p.values()):raise ValueError('invalid model weights')
    def payoff(self,environment):
        e=np.atleast_2d(np.asarray(environment,dtype=np.float32))
        if e.shape[1]!=K or not np.isfinite(e).all():raise ValueError('expected 30 finite standardized variables')
        P=self.p;h=e
        for i in range(3):
            a=h@P[f'w{i}']+P[f'b{i}'];t=a-a.mean(1,keepdims=True);q=t/np.sqrt((t*t).mean(1,keepdims=True)+np.float32(1e-5));ln=q*P[f'g{i}']+P[f'l{i}'];h=ln*np.float32(.5)*(1+erf(ln/np.float32(np.sqrt(2))))
        heads=[]
        for i in (3,4):
            w=P[f'w{i}'];u=P[f'spec_u{i}'];v=P[f'spec_v{i}'];sig=v@(w@u)
            if sig<=0:raise ArithmeticError('invalid spectral normalization')
            heads.append((h@(w/sig)+P[f'b{i}']).reshape(-1,N,RANK))
        U,V=heads;A=np.clip(U@V.transpose(0,2,1),-2,2);A[:,np.arange(N),np.arange(N)]=0
        residual=A-((A*self.H).sum((1,2))/self.hnorm)[:,None,None]*self.H
        beta=np.float32(2)*np.tanh((e@P['beta_w']+P['beta_b'])/np.float32(2))
        phylo=beta[:,None,None]*self.H;return residual+phylo,beta,residual,phylo
    def integrate(self,z,L,total):
        z=np.asarray(z,dtype=np.float32);L=np.asarray(L,dtype=np.float32);total=np.asarray(total,dtype=np.float32)
        if z.ndim!=2 or z.shape[1]!=N or L.shape!=(len(z),N,N) or total.shape!=(len(z),):raise ValueError('invalid batch dimensions')
        if not np.isfinite(z).all() or (z<0).any() or not np.allclose(z.sum(1),1,atol=1e-5) or not np.isfinite(total).all() or (total<=0).any():raise ValueError('invalid composition or total abundance')
        ids=np.argsort(-(z>0).astype('int8'),axis=1,kind='stable')[:,:int((z>0).sum(1).max())];bi=np.arange(len(z))[:,None,None];sub=L[bi,ids[:,:,None],ids[:,None,:]];s=np.take_along_axis(z,ids,1)
        Q=(s*(sub@s[...,None])[...,0]).sum(1);step=np.clip(np.log1p(total)/self.mutref,.25,2)[:,None]/5
        for _ in range(15):
            f=(sub@s[...,None])[...,0];avg=(s*f).sum(1,keepdims=True);s=np.maximum(s+step*s*(f-avg),0);s/=s.sum(1,keepdims=True)
        p=np.zeros_like(z);np.put_along_axis(p,ids,s,axis=1)
        if not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-5) or (p[z==0]!=0).any():raise ArithmeticError('invalid endpoint')
        return p,Q
