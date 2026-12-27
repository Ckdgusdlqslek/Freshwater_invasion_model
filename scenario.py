"""Run one or multiple explicitly specified scenarios from a JSON input file."""
import argparse,json
from pathlib import Path
from inference import Predictor,to_jsonable

def main():
    p=argparse.ArgumentParser();p.add_argument('--metadata',required=True);p.add_argument('--basis',required=True);p.add_argument('--weights',default=str(Path(__file__).with_name('model_weights.npz')));p.add_argument('--water-model');p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    model=Predictor(a.metadata,a.basis,a.weights,a.water_model);inp=json.loads(Path(a.input).read_text(encoding='utf-8'));out=model.run_scenarios(inp['baseline'],inp['scenarios']) if 'scenarios' in inp else model.predict(**inp)
    Path(a.output).write_text(json.dumps(to_jsonable(out),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
