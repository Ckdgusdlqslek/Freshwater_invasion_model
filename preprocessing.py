"""Prepare named observations using the model's training-time preprocessing metadata."""
import json
import hashlib
from pathlib import Path
import numpy as np

def prepare_counts_input(env_by_name,counts_by_species,*,metadata,delta_t=1):
    """metadata: dict or JSON path with environment_order, species_order, mean, scale.
    Missing species are accepted as zero only if they were actually surveyed.
    """
    if not isinstance(metadata,dict):
        metadata=json.loads(Path(metadata).read_text(encoding="utf-8"))
    # Match the ordered species, variables, and scaling values without publishing them.
    keys=("environment_order","species_order","mean","scale")
    payload={k:metadata[k] for k in keys}
    fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,
        separators=(",",":"),allow_nan=False).encode()).hexdigest()
    if fingerprint!="c82affa32523b4b0657bf7fd526f6251a1edfbc8afe774ca2b7515e5dc369877":
        raise ValueError("Preprocessing metadata does not match the model training schema.")
    eo=metadata["environment_order"];so=metadata["species_order"]
    mean=np.asarray(metadata["mean"],dtype=np.float64)
    scale=np.asarray(metadata["scale"],dtype=np.float64)
    if len(eo)!=15 or len(set(eo))!=15 or len(so)!=171 or len(set(so))!=171 or mean.shape!=(15,) or scale.shape!=(15,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("Invalid ordered training metadata.")
    if set(env_by_name)!=set(eo) or set(counts_by_species)-set(so) or float(delta_t)!=1.0:
        raise ValueError("Environment names, species names or observation interval mismatch.")
    e=np.asarray([env_by_name[k] for k in eo],dtype=np.float64)
    counts=np.asarray([counts_by_species.get(k,0) for k in so],dtype=np.float32)
    if not np.isfinite(e).all() or not np.isfinite(counts).all() or (counts<0).any() or not np.isfinite(counts.sum()) or counts.sum()<=0:
        raise ValueError("Invalid observations.")
    standardized=((e-mean)/scale).astype(np.float32)
    if not np.isfinite(standardized).all():raise ValueError("Nonfinite standardized environment.")
    return counts,standardized

def predict_counts_scenario(env_by_name,counts_by_species,*,metadata,candidate_indices=(),weights_path=None):
    from inference import predict
    z,e=prepare_counts_input(env_by_name,counts_by_species,metadata=metadata)
    return predict(z,e,candidate_indices,weights_path=weights_path)
