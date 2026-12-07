"""Preprocess raw inputs and run inference with a restored scenario model."""

import numpy as np
import torch


def prepare_counts_input(
    env_by_name,
    counts_by_species,
    *,
    scaler,
    env_order,
    species_order,
    delta_t=1,
):
    if set(env_by_name) != set(env_order):
        missing = sorted(set(env_order) - set(env_by_name))
        extra = sorted(set(env_by_name) - set(env_order))
        raise ValueError(f"환경 변수 불일치: 누락={missing}, 추가={extra}")

    unknown = sorted(set(counts_by_species) - set(species_order))
    if unknown:
        raise ValueError(f"모델 종 목록에 없는 종: {unknown}")

    env = np.asarray([env_by_name[name] for name in env_order], dtype=np.float64)
    counts = np.asarray(
        [counts_by_species.get(name, 0.0) for name in species_order],
        dtype=np.float32,
    )
    if not np.isfinite(env).all() or not np.isfinite(counts).all():
        raise ValueError("환경값과 개체수는 유한해야 합니다.")
    if (counts < 0).any():
        raise ValueError("개체수에 음수가 있습니다.")

    total = counts.sum(dtype=np.float32)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("총 abundance는 유한한 양수여야 합니다.")
    if float(delta_t) != 1.0:
        raise ValueError("현재 구현은 1년 간격만 지원합니다.")

    return {
        "et": scaler.transform(env[None, :]).astype(np.float32),
        "zt": (counts / total)[None, :],
        "mut": np.asarray([np.log1p(total)], dtype=np.float32),
        "delta_t": np.asarray([delta_t], dtype=np.float32),
    }


def predict_counts_scenario(
    env_by_name,
    counts_by_species,
    *,
    scaler,
    env_order,
    species_order,
    enc,
    lamgen,
    replicator,
    delta_t=1,
):
    """Run inference using the CPU model restored in S0 and set to eval mode."""
    x = prepare_counts_input(
        env_by_name,
        counts_by_species,
        scaler=scaler,
        env_order=env_order,
        species_order=species_order,
        delta_t=delta_t,
    )
    zt, et, dt, mut = (
        torch.from_numpy(x[name])
        for name in ("zt", "et", "delta_t", "mut")
    )

    with torch.inference_mode():
        lam = lamgen(enc(et))
        z_hat, q = replicator(zt, lam, dt, mut)

    z_hat = z_hat[0].cpu().numpy()
    if not np.isfinite(z_hat).all():
        raise ValueError("예측 조성에 NaN 또는 Inf가 있습니다.")
    if (z_hat < 0).any() or not np.isclose(z_hat.sum(), 1.0, atol=1e-6, rtol=0):
        raise ValueError("예측 조성이 비음수·합계 1 조건을 만족하지 않습니다.")

    return {
        "z_hat": z_hat,
        "Q": float(q.item()),
        "lambda": lam[0].detach().cpu().numpy().copy(),
        "inputs": x,
    }
