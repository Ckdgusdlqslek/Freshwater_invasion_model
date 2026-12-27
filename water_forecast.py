"""One-year water forecast from current and strictly prior observations.
The fitted model is the original Phase01 train-only hybrid predictor.
"""
import numpy as np

def forecast(artifact,current,round_number,previous=None,gap_years=None):
    """Return delta and future in original units; clip predicted non-pH values at zero.
    Accepts either vector of 15 or batch (n,15). Previous means previous same-round
    observation; partially missing history is supported exactly as Phase01.
    """
    x=np.asarray(current,float);one=x.ndim==1;x=np.atleast_2d(x);n=len(x)
    if x.shape!=(n,15) or not np.isfinite(x).all():raise ValueError('current water must have 15 finite values')
    rounds=np.broadcast_to(np.asarray(round_number),(n,))
    if not np.isin(rounds,[1,2]).all():raise ValueError('round must be 1 or 2')
    lag=np.full_like(x,np.nan) if previous is None else np.broadcast_to(np.asarray(previous,float),x.shape)
    gap=np.full(n,np.nan) if gap_years is None else np.broadcast_to(np.asarray(gap_years,float),(n,))
    if np.isinf(lag).any() or np.isinf(gap).any() or np.any(np.isfinite(gap)&(gap<=0)) or np.any(np.isfinite(lag).any(axis=1)&~np.isfinite(gap)):raise ValueError('prior observations require a positive finite year gap')
    cur=np.column_stack([x,(rounds==2).astype(float)])
    hist=np.column_stack([cur,lag,(x-lag)/gap[:,None],gap,np.isfinite(gap).astype(float)])
    preds=[np.zeros_like(x)]
    for kind,ft in [('current',cur),('history',hist)]:
        prep,model=artifact['models'][kind];preds.append(model.predict(prep.transform(ft)))
    choice=np.asarray(artifact['choice']);delta=np.stack(preds)[choice,:,np.arange(15)].T
    future=x+delta;nonnegative=np.array([v!='pH' for v in artifact['env']]);future[:,nonnegative]=np.maximum(future[:,nonnegative],0.);delta=future-x
    assert np.isfinite(delta).all()
    return (delta[0],future[0]) if one else (delta,future)
