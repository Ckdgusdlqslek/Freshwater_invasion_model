"""Predict community composition from ordered counts and standardized environmental inputs."""
from pathlib import Path
from operator import index
import torch
from model import FishModel,N,K,GAMMA,ALPHA,BETA,MUTREF

def load_model(weights_path=None):
    path=Path(weights_path) if weights_path is not None else Path(__file__).with_name("model_weights.pt")
    data=torch.load(path,map_location="cpu",weights_only=True)
    expected=dict(N=N,K=K,rank=16,gamma=GAMMA,alpha=ALPHA,beta=BETA,euler_steps=15,mutref=MUTREF,seed=20261223,best_epoch=22)
    if data["config"] != expected:
        raise ValueError("Checkpoint configuration does not match the model architecture and settings.")
    model=FishModel()
    model.load_state_dict(data["state_dict"],strict=True)
    return model.eval()

@torch.inference_mode()
def predict(counts,standardized_environment,candidate_indices=(),*,weights_path=None):
    """Predict the resident community and optionally simulate rare candidate introductions."""
    counts=torch.as_tensor(counts,dtype=torch.float32,device="cpu")
    env=torch.as_tensor(standardized_environment,dtype=torch.float32,device="cpu")
    if counts.shape!=(N,) or env.shape!=(K,):
        raise ValueError("Expected 171 counts and 15 standardized environmental inputs.")
    total=counts.sum()
    if not(counts.isfinite().all() and env.isfinite().all() and total.isfinite() and total>0 and (counts>=0).all()):
        raise ValueError("Invalid counts or environment.")
    ids=[index(i) for i in candidate_indices]
    if len(set(ids))!=len(ids) or any(i<0 or i>=N or counts[i]!=0 for i in ids):
        raise ValueError("Candidates must be distinct baseline-unobserved species indices.")
    model=load_model(weights_path)
    z=(counts/total)[None,:]
    mu=total.log1p().reshape(1)
    end,q,lam=model(env[None,:],z,mu)
    if not (torch.isfinite(end).all() and (end>=0).all() and torch.allclose(end.sum(1),torch.ones(1),atol=1e-6) and (end[z==0]==0).all()):
        raise ArithmeticError("Invalid predicted composition.")
    growth={}
    eps,delta=1e-4,1e-12
    for i in ids:
        seed=(1-eps)*z
        seed[0,i]=eps
        endpoint,_=model.integrate(seed,lam,mu)
        growth[i]=torch.log((endpoint[0,i]+delta)/(eps+delta)).item()
    movement=0.5*(end-z).abs().sum().item()
    return {"baseline_composition":z[0],"composition":end[0],"lambda":lam[0],"Q":q.item(),
            "movement_BC":movement,"instability_proxy_1y":movement,
            "candidate_growth":growth,"candidate_resistance":{i:-g for i,g in growth.items()},
            "resistance_fraction":sum(g<=0 for g in growth.values())/len(ids) if ids else None}

if __name__=="__main__":
    res=predict([3,2]+[0]*169,[0]*15,[2,3])
    print("Composition shape:",res["composition"].shape,"sum:",res["composition"].sum().item())
    print("Lambda shape:",res["lambda"].shape,"Q:",res["Q"],"movement BC:",res["movement_BC"])
    print("Exploratory candidate resistance:",res["candidate_resistance"])
