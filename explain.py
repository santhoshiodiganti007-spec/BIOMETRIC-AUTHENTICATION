"""Feature occlusion explanations relative to a train-mean baseline, not causal claims."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import AuthModel
from train import batch

def explain(model, probe, template, names):
    model.eval()
    with torch.no_grad():
        score=float((model(**probe)[0]*template).sum())
        changes={}
        for modality in ['key','mouse']:
            for i,name in enumerate(names[modality]):
                altered={k:v.clone() for k,v in probe.items()}
                altered[modality][:,:,i]=0
                changed=float((model(**altered)[0]*template).sum())
                changes[modality+'/'+name]=score-changed
    return {'similarity':score,'feature_occlusion_score_deltas':changes,
            'interpretation':'Positive: removing feature lowers similarity. Negative: removing it raises similarity. Baseline-dependent, not causal.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',default='.');p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();base=Path(a.base)
    c=torch.load(base/f'runs/gated_{a.seed}/best.pt',map_location='cpu',weights_only=False)
    d=dict(np.load(base/'data/processed/windows.npz'));model=AuthModel(4,8);model.load_state_dict(c['model']);model.eval()
    u=c['manifest']['split']['validation'][0]
    ids=np.flatnonzero((d['user']==u)&d['key_mask'].any(1)&d['mouse_mask'].any(1))
    ids=ids[np.argsort(d['time'][ids])];session=d['session'][ids[0]]
    enroll=ids[d['session'][ids]==session];probe=ids[d['session'][ids]!=session][:1]
    with torch.no_grad():template=F.normalize(model(**batch(d,enroll,'cpu')).mean(0),dim=0)
    result=explain(model,batch(d,probe,'cpu'),template,{'key':c['manifest']['key_features'],'mouse':c['manifest']['mouse_features']})
    (base/f'runs/gated_{a.seed}/explanation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
