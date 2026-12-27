"""Predict water and community jointly; run explicitly labelled hypothetical scenarios."""
import json,hashlib
from pathlib import Path
from operator import index
import numpy as np
from model import FishModel,N
from water_forecast import forecast

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def read_config(metadata):
    if isinstance(metadata,dict):return metadata
    return json.loads(Path(metadata).read_text(encoding='utf-8'))

class Predictor:
    def __init__(self,metadata,basis_path,weights_path,water_model_path=None):
        meta=read_config(metadata);self.meta=meta
        self.env=meta['environment_order'];self.species=meta['species_order'];self.mean=np.asarray(meta['mean'],float);self.scale=np.asarray(meta['scale'],float)
        if len(self.env)!=15 or len(set(self.env))!=15 or len(self.species)!=N or len(set(self.species))!=N or self.mean.shape!=(30,) or self.scale.shape!=(30,) or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or (self.scale<=0).any():raise ValueError('invalid ordered training metadata')
        for name,path in [('basis_sha256',basis_path),('weights_sha256',weights_path),('water_model_sha256',water_model_path)]:
            if path is not None and sha(path)!=meta[name]:raise ValueError(f'{name} mismatch: use matching calibration and weights')
        self.model=FishModel(weights_path,np.load(basis_path,allow_pickle=False),meta['mutref']);self.water=None
        if water_model_path is not None:
            import joblib
            # Only load the trusted, checksum-verified original trained artifact.
            self.water=joblib.load(water_model_path)
            if self.water['env']!=self.env:raise ValueError('water model variable-order mismatch')
    def _vector(self,value,names,allow_missing=False):
        if isinstance(value,dict):
            if set(value)!=set(names):raise ValueError('provide every named variable in the trained order; explicit NaN only for missing past water')
            value=[value[k] for k in names]
        a=np.asarray(value,float)
        if a.shape!=(len(names),) or np.isinf(a).any() or (not allow_missing and not np.isfinite(a).all()):raise ValueError('invalid ordered input')
        return a
    def predict(self,counts,current,*,round_number=None,previous=None,gap_years=None,predicted_delta=None,future_override=None,candidate_indices=(),epsilon=1e-4):
        n=self._vector(counts,self.species);x=self._vector(current,self.env)
        if np.any(n<0) or not np.isfinite(n.sum()) or n.sum()<=0 or not 0<epsilon<1:raise ValueError('invalid counts or rare introduction mass')
        nonnegative=np.array([k!='pH' for k in self.env]);
        if (x[nonnegative]<0).any():raise ValueError('negative current concentration')
        if predicted_delta is not None and future_override is not None:raise ValueError('provide delta OR future override, not both')
        if future_override is not None:
            future=self._vector(future_override,self.env);delta=future-x;mode='hypothetical_future'
        elif predicted_delta is not None:
            delta=self._vector(predicted_delta,self.env);future=x+delta;mode='supplied_delta'
        else:
            if self.water is None or round_number is None:raise ValueError('automatic forecast requires a water model and survey round')
            lag=None if previous is None else self._vector(previous,self.env,allow_missing=True)
            delta,future=forecast(self.water,x,round_number,lag,gap_years);mode='train_only_forecast'
        if not np.isfinite(future).all() or (future[nonnegative]<-1e-10).any():raise ValueError('negative or nonfinite scenario future concentration')
        e=((np.r_[x,delta]-self.mean)/self.scale).astype(np.float32);total=np.array([n.sum()],np.float32);z=(n/n.sum()).astype(np.float32);L,beta,res,phylo=self.model.payoff(e);p,Q=self.model.integrate(z[None],L,total);p=p[0]
        ids=[self.species.index(i) if isinstance(i,str) else index(i) for i in candidate_indices]
        if len(set(ids))!=len(ids) or any(i<0 or i>=N or z[i]>0 for i in ids):raise ValueError('candidate species must be distinct and absent at baseline')
        growth={}
        if ids:
            zi=np.repeat(((1-epsilon)*z)[None],len(ids),axis=0);zi[np.arange(len(ids)),ids]=epsilon
            end,_=self.model.integrate(zi,np.broadcast_to(L,(len(ids),N,N)),np.repeat(total,len(ids)))
            for k,j in enumerate(ids):
                g=float(np.log((end[k,j]+1e-12)/(epsilon+1e-12)));rate=float((L[0]@zi[k])[j]-zi[k]@L[0]@zi[k]);growth[self.species[j]]=dict(log_relative_abundance_growth=g,initial_relative_fitness=rate,resistance=-g)
        movement=float(.5*np.abs(p-z).sum());q_ann=float(z@res[0]@z);q_phy=float(z@phylo[0]@z)
        return dict(input_mode=mode,environment_order=self.env,species_order=self.species,current_environment=x,predicted_environment_change=delta,predicted_future_environment=future,standardized_environment=e,baseline_composition=z,composition=p,lambda_matrix=L[0],lambda_ann_residual=res[0],lambda_phylogenetic=phylo[0],beta=float(beta[0]),Q=float(Q[0]),Q_ann=q_ann,Q_phylo=q_phy,movement_BC=movement,instability_proxy_1y=movement,candidate_growth=growth,resistance_fraction=float(np.mean([a['log_relative_abundance_growth']<=0 for a in growth.values()])) if growth else None)
    def run_scenarios(self,baseline,scenarios):
        """All scenarios inherit the given baseline. Override current, counts, future or delta.
        Returns full results and paired differences, without claiming causal effects.
        """
        base=self.predict(**baseline);out={}
        for name,overrides in scenarios.items():
            inp={**baseline,**overrides}
            if 'future_override' in overrides:inp.pop('predicted_delta',None)
            if 'predicted_delta' in overrides:inp.pop('future_override',None)
            result=self.predict(**inp)
            result['difference_from_baseline']={k:result[k]-base[k] for k in ['beta','Q','Q_ann','Q_phylo','movement_BC','composition','predicted_environment_change','predicted_future_environment']}
            result['difference_from_baseline']['candidate_growth']={s:result['candidate_growth'][s]['log_relative_abundance_growth']-base['candidate_growth'][s]['log_relative_abundance_growth'] for s in result['candidate_growth'].keys()&base['candidate_growth'].keys()}
            out[name]=result
        return {'baseline':base,'scenarios':out}

def to_jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:to_jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [to_jsonable(v) for v in x]
    return x
