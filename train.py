"""Train on development identities; calibrate only on validation identities."""
import argparse, json, random, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_curve, roc_auc_score
from model import AuthModel, supervised_contrastive

FIELDS = ['key','mouse','key_mask','mouse_mask']

def batch(data, indices, device):
    return {k: torch.from_numpy(data[k][indices]).to(device) for k in FIELDS}

def trials(model, data, users, device, missing=None):
    """Enroll first paired session; probes from distinct sessions, with matched impostor counts."""
    model.eval()
    paired = data['key_mask'].any(1) & data['mouse_mask'].any(1)
    templates, probes = {}, {}
    with torch.no_grad():
        for u in users:
            ids = np.flatnonzero((data['user'] == u) & paired)
            ids = ids[np.argsort(data['time'][ids])]
            first = data['session'][ids[0]]
            enrollment = ids[data['session'][ids] == first]
            query = ids[data['session'][ids] != first]
            assert len(query) and not set(enrollment) & set(query)
            templates[u] = F.normalize(model(**batch(data,enrollment,device)).mean(0),dim=0)
            emb = []
            for start in range(0,len(query),32):
                b = batch(data,query[start:start+32],device)
                if missing:
                    b[missing+'_mask'].zero_()
                emb.append(model(**b))
            probes[u] = torch.cat(emb)
        scores, truth = [], []
        for i,u in enumerate(users):
            genuine = (probes[u] @ templates[u]).cpu().tolist()
            other = users[(i+1)%len(users)]
            impostor = (probes[u] @ templates[other]).cpu().tolist()
            scores.extend(genuine+impostor)
            truth.extend([1]*len(genuine)+[0]*len(impostor))
    return np.asarray(truth), np.asarray(scores)

def metrics(y, s, threshold=None):
    far, tpr, thresholds = roc_curve(y,s)
    frr = 1-tpr
    i = int(np.argmin(np.abs(far-frr)))
    if threshold is None:
        threshold = float(thresholds[i])
    accept = s >= threshold
    return dict(accuracy=float((accept==y).mean()), FAR=float(accept[y==0].mean()),
        FRR=float((~accept[y==1]).mean()), EER=float((far[i]+frr[i])/2),
        AUC=float(roc_auc_score(y,s)), threshold=threshold, genuine_trials=int(sum(y)),
        impostor_trials=int(sum(y==0)), eer_method='Nearest empirical ROC crossing; descriptive only')

def main(args):
    torch.set_num_threads(2)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    root=Path(args.base); out=root/'runs'/f'{args.mode}_{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    source=root/'data/processed'
    data=dict(np.load(source/'windows.npz'))
    manifest=json.loads((source/'manifest.json').read_text())
    digest=hashlib.sha256((source/'windows.npz').read_bytes()).hexdigest()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=AuthModel(4,8,args.mode).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    start,best=0,float('inf')
    if (out/'last.pt').exists():
        c=torch.load(out/'last.pt',map_location=device,weights_only=False)
        assert c['digest']==digest and c['mode']==args.mode
        model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer'])
        scaler.load_state_dict(c['scaler']);start=c['epoch']+1;best=c['best']
        torch.set_rng_state(c['torch_rng'].cpu());np.random.set_state(c['numpy_rng'])
        if device=='cuda' and c.get('cuda_rng') is not None: torch.cuda.set_rng_state_all(c['cuda_rng'])
    groups={}
    for u in manifest['split']['train']:
        mask=data['user']==u
        if args.mode in ['keyboard','mouse']:
            mask &= data['key_mask' if args.mode=='keyboard' else 'mouse_mask'].any(1)
        groups[u]=np.flatnonzero(mask)
    assert all(len(v)>=2 for v in groups.values())
    for epoch in range(start,args.epochs):
        model.train(); losses=[]
        for step in range(args.steps):
            chosen=np.random.choice(list(groups),min(4,len(groups)),replace=False)
            ids=np.concatenate([np.random.choice(groups[u],min(4,len(groups[u])),replace=False) for u in chosen])
            b=batch(data,ids,device)
            if args.mode=='gated':
                both=b['key_mask'].any(1)&b['mouse_mask'].any(1)
                drop=torch.rand(len(ids),device=device)
                b['key_mask'][both & (drop<.1)]=False
                b['mouse_mask'][both & (drop>=.1)&(drop<.2)]=False
            _,labels=np.unique(data['user'][ids],return_inverse=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,enabled=device=='cuda'):
                z=model(**b)
                loss=supervised_contrastive(z.float(),torch.tensor(labels,device=device))
            scaler.scale(loss).backward();scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            scaler.step(opt);scaler.update();losses.append(float(loss))
        y,s=trials(model,data,manifest['split']['validation'],device)
        val=metrics(y,s)
        if val['EER']<best:
            best=val['EER']
            torch.save({'model':model.state_dict(),'threshold':val['threshold'],'mode':args.mode,
                        'manifest':manifest,'digest':digest},out/'best.pt')
        checkpoint=dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
            epoch=epoch,best=best,mode=args.mode,digest=digest,torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None)
        torch.save(checkpoint,out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
        log=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=val)
        with (out/'training.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
        print(json.dumps(log),flush=True)
    if args.test:
        if (out/'test.json').exists():
            print('Existing test result retained. Do not tune on test results.');return
        c=torch.load(out/'best.pt',map_location=device,weights_only=False)
        model.load_state_dict(c['model'])
        y,s=trials(model,data,manifest['split']['test'],device)
        result=metrics(y,s,c['threshold'])
        result.update(mode=args.mode,seed=args.seed,epochs=args.epochs,steps=args.steps,
            dataset='UEBA',scope='small held-out-user research experiment; not production validation')
        if args.mode in ['gated','average']:
            for missing in ['key','mouse']:
                yy,ss=trials(model,data,manifest['split']['test'],device,missing)
                result['missing_'+missing]=metrics(yy,ss,c['threshold'])
        (out/'test.json').write_text(json.dumps(result,indent=2))
        np.savez(out/'test_scores.npz',labels=y,scores=s)
        print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',default='.')
    p.add_argument('--mode',choices=['keyboard','mouse','average','gated'],default='gated')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--test',action='store_true')
    main(p.parse_args())
