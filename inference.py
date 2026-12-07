"""Inference on aligned counts and training-standardized environmental inputs."""
from pathlib import Path
import torch
from model import EnvEncoder, LambdaGenerator, ReplicatorForward

@torch.inference_mode()
def predict(counts, standardized_environment, candidate_indices=()):
    p = torch.load(Path(__file__).with_name("model_weights.pt"), map_location="cpu", weights_only=True)
    c = p["config"]
    counts = torch.as_tensor(counts, dtype=torch.float32, device="cpu")
    env = torch.as_tensor(standardized_environment, dtype=torch.float32, device="cpu")
    if counts.shape != (c["N"],) or env.shape != (c["K"],):
        raise ValueError("Expected 171 counts and 15 standardized environmental inputs")
    total = counts.sum()
    if not (counts.isfinite().all() and env.isfinite().all() and total.isfinite()
            and total > 0 and (counts >= 0).all()):
        raise ValueError("Invalid counts or environmental values")
    enc = EnvEncoder(c["K"], c["HDIM"]).eval()
    gen = LambdaGenerator(c["HDIM"], c["N"], c["RANK"]).eval()
    enc.load_state_dict(p["encoder"])
    gen.load_state_dict(p["generator"])
    rep = ReplicatorForward(c["N_EULER_STEPS"], c["MUTREF"], c["MU_MIN"], c["MU_MAX"]).eval()
    z = (counts / total)[None, :]
    lam = gen(enc(env[None, :]))
    end, q = rep(z, lam, torch.ones(1), total.log1p().reshape(1))
    from operator import index
    ids = [index(i) for i in candidate_indices]
    if len(set(ids)) != len(ids) or any(i < 0 or i >= c["N"] or counts[i] != 0 for i in ids):
        raise ValueError("Candidates must be distinct, baseline-undetected species indices")
    growth = {}
    eps, delta = 1e-4, 1e-12
    for i in ids:
        seed = (1-eps)*z
        seed[0, i] = eps
        endpoint, _ = rep(seed, lam, torch.ones(1), total.log1p().reshape(1))
        growth[i] = torch.log((endpoint[0,i]+delta)/(eps+delta)).item()
    movement = 0.5 * (end-z).abs().sum().item()
    return {"baseline_composition": z[0], "composition": end[0], "lambda": lam[0], "Q": q.item(),
            "movement_BC": movement, "instability_proxy_1y": movement,
            "candidate_growth": growth, "candidate_resistance": {i:-g for i,g in growth.items()},
            "resistance_fraction": sum(g <= 0 for g in growth.values())/len(ids) if ids else None}

if __name__ == "__main__":
    # Artificial inputs; positions are not identified as real species.
    result = predict([3, 2] + [0]*169, [0]*15, [2,3])
    print("Candidate resistance:", result["candidate_resistance"], "non-growing fraction:", result["resistance_fraction"])
    print("Predicted composition:", result["composition"].shape,
          "sum:", result["composition"].sum().item(), "Lambda:", result["lambda"].shape,
          "Q:", result["Q"], "movement_BC:", result["movement_BC"])
