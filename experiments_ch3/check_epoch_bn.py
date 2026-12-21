"""CPU-only sensitivity analysis on EMA copies. No optimizer or dataset writes."""
import os
import json
import time
import torch
from experiments_ch3.trace_val_cls import RUNS,loader,evaluate


def capture(folder):
    snapshots=[]
    for epoch in (6,7,8):
        src=folder/f'.cpu_ema_{epoch}.pt'
        dst=folder/f'.bn_check_{epoch}.pt'
        while not dst.exists():
            if src.exists():
                try:
                    os.link(src,dst)
                    break
                except FileNotFoundError:
                    pass
            if (folder/'summary.json').exists():
                for link in snapshots: link.unlink(missing_ok=True)
                return []
            time.sleep(2)
        snapshots.append(dst)
    return snapshots


def read(path):
    return torch.load(path,map_location='cpu',weights_only=False).float().eval()


@torch.no_grad()
def compare(folder,shots,batches):
    moments=[]
    for path in shots:
        model=read(path)
        moments.append({k:b.clone() for k,b in model.named_buffers() if k.endswith(('.running_mean','.running_var'))})
        del model
    if not moments[0] or not all(m.keys()==moments[0].keys() for m in moments):
        raise ValueError('Unexpected normalization layers')
    common={k:torch.stack([m[k] for m in moments]).mean(0) for k in moments[0]}
    results={}
    for e,path in enumerate(shots,6):
        model=read(path)
        for k,b in model.named_buffers():
            if k in common: b.copy_(common[k])
        results[str(e)]=evaluate(model,batches)
        print(folder.name,e,results[str(e)],flush=True)
        del model
    orig=json.loads((folder/'val_cls_components.json').read_text())
    def dip(d,key='val_cls'):
        return d['7'][key]-(d['6'][key]+d['8'][key])/2
    out=dict(method='Mean EMA BN running means and running variances over epochs 6/7/8, same statistics applied to all three copies. No updates. CPU, 385 val images.',
             buffers=len(common),fixed_bn=results,original_contrast=dip(orig),fixed_contrast=dip(results),csv_contrast=dip(orig,'csv'),
             max_replay_gap=max(orig[str(k)]['replay_gap'] for k in (6,7,8)))
    (folder/'val_cls_bn_check.json').write_text(json.dumps(out,indent=2)+'\n')
    print(folder.name,'original vs fixed',dip(orig),dip(results),flush=True)
    for path in shots: path.unlink()


def main():
    torch.set_num_threads(3)
    batches=loader()
    for v,seed in [('iasffm',1),('iasffm',2),('fr_crr',0),('iasffm_fr_crr',0)]:
        folder=RUNS/f'r18_{v}_baseline_seed{seed}'
        if (folder/'val_cls_bn_check.json').exists(): continue
        shots=capture(folder)
        if not shots:
            print('Unavailable early checkpoints',folder.name,flush=True)
            continue
        while not (folder/'val_cls_components.json').exists() or '8' not in json.loads((folder/'val_cls_components.json').read_text()):
            time.sleep(5)
        compare(folder,shots,batches)


if __name__=='__main__':
    main()
