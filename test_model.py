"""Integration test for the published checkpoint and separately supplied calibration assets."""
import argparse,json
from pathlib import Path
import numpy as np
from inference import Predictor
from water_forecast import forecast

def test(metadata,basis,weights,water_model):
    p=Predictor(metadata,basis,weights,water_model); current=p.mean[:15].copy(); counts=np.zeros(171);counts[:2]=[3,2]
    base=dict(counts=counts,current=current,round_number=1,candidate_indices=[2,3])
    r=p.predict(**base); assert np.allclose(r['predicted_future_environment'],current+r['predicted_environment_change'])
    assert r['predicted_environment_change'].shape==(15,) and r['composition'].shape==(171,)
    assert np.isclose(r['composition'].sum(),1,atol=1e-6) and (r['composition'][2:]==0).all()
    H=p.model.H;A=r['lambda_ann_residual'];L=r['lambda_matrix'];assert np.allclose(L,A+r['lambda_phylogenetic']) and abs((A*H).sum()/np.square(H).sum())<1e-6
    assert abs(r['Q']-r['Q_ann']-r['Q_phylo'])<1e-6
    assert np.isfinite(r['candidate_growth'][p.species[2]]['log_relative_abundance_growth'])
    future=r['predicted_future_environment'].copy();future[1]*=1.2
    out=p.run_scenarios(base,{'future_condition':{'future_override':future},'no_change':{'predicted_delta':np.zeros(15)}})
    assert np.allclose(out['scenarios']['future_condition']['predicted_future_environment'],future)
    assert np.allclose(out['scenarios']['no_change']['predicted_environment_change'],0)
    named=p.predict(dict(zip(p.species,counts)),dict(zip(p.env,current)),predicted_delta=dict(zip(p.env,r['predicted_environment_change'])))
    assert np.allclose(named['composition'],r['composition'],atol=1e-6)
    # Malformed/mixed scenarios must be rejected.
    try:p.predict(**base,predicted_delta=np.zeros(15),future_override=current)
    except ValueError:pass
    else:raise AssertionError('mixed scenario accepted')
    print('PASS: water forecast, 15 deltas, composition, payoff decomposition, Q, candidate introduction, scenarios, named input')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--metadata',required=True);a.add_argument('--basis',required=True);a.add_argument('--weights',required=True);a.add_argument('--water-model',required=True);x=a.parse_args();test(x.metadata,x.basis,x.weights,x.water_model)
