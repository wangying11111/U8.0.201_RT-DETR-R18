"""Read only local training checkpoints on CPU. Decompose the main val VFL without training hooks."""
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
import torch.nn.functional as F
import yaml
from ultralytics.models.rtdetr.val import RTDETRDataset
from ultralytics.data.build import build_dataloader
from ultralytics.cfg import get_cfg

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'runs_ch3/seed_fr'
DATA = ROOT.parent/'dataset/tomato_clean_v2'
TARGETS = (5,6,7,8,9,14,24,31)


def loader():
    data = yaml.safe_load((DATA/'tomato_clean_v2.yaml').read_text())
    ds = RTDETRDataset(img_path=str(DATA/'images/val'), imgsz=640, batch_size=16, augment=False,
                       rect=False, hyp=get_cfg(), data=data, cache=None, letterbox=False)
    if len(ds)!=385 or sum(len(d['cls']) for d in ds.labels)!=3582:
        raise ValueError('Unexpected validation set')
    return build_dataloader(ds,16,0,shuffle=False,rank=-1)


@torch.no_grad()
def evaluate(model, batches, limit=None):
    model=model.float().eval()
    if not hasattr(model,'criterion'):
        model.criterion=model.init_criterion().eval()
    rows=[]
    def collect(module,args,out):
        if capture:
            return
        logits,score,label=args
        label=label.bool()
        bce=F.binary_cross_entropy_with_logits(logits,score,reduction='none')
        pos=bce*score*label
        neg=bce*.75*logits.sigmoid().square()*(~label)
        floor=score*(-torch.xlogy(score,score)-torch.xlogy(1-score,1-score))
        matched=label.any(-1,keepdim=True)
        scale=model.criterion.loss_gain['class']/int(label.sum())
        capture.update(iou_floor=float(floor.sum()*scale),positive_excess=float((pos-floor).sum()*scale),
                       wrong_class=float((neg*matched).sum()*scale),unmatched=float((neg*(~matched)).sum()*scale))
    hook=model.criterion.vfl.register_forward_hook(collect)
    try:
        for batch in batches:
            capture={}
            batch['img']=batch['img'].float()/255
            value=float(model.loss(batch,model(batch['img']))[1][1])
            if abs(value-sum(capture.values()))>1e-4:
                raise ValueError((value,capture))
            rows.append(dict(val_cls=value,**capture))
            if limit and len(rows)>=limit: break
    finally:
        hook.remove()
    return {key:sum(r[key] for r in rows)/len(rows) for key in rows[0]}


def replay(snapshot, dest, ep, csv_loss, batches):
    ema=torch.load(snapshot,map_location='cpu',weights_only=False)
    stats=evaluate(ema,batches)
    stats['csv']=csv_loss
    stats['replay_gap']=abs(csv_loss-stats['val_cls'])
    print(dest.parent.name,ep,stats,flush=True)
    history=json.loads(dest.read_text()) if dest.exists() else {}
    history[str(ep)]=stats
    temp=dest.with_suffix('.partial')
    temp.write_text(json.dumps(history,indent=2)+'\n')
    temp.replace(dest)
    snapshot.unlink()


def main():
    torch.set_num_threads(4)
    batches=loader()
    worker=ThreadPoolExecutor(max_workers=1)
    jobs=[]
    for v,seed in (('iasffm',1),('iasffm',2),('fr_crr',0),('iasffm_fr_crr',0)):
        name=f'r18_{v}_baseline_seed{seed}'
        train=RUNS/name/'train'/name
        path=train/'weights/last.pt'
        dest=RUNS/name/'val_cls_components.json'
        history=json.loads(dest.read_text()) if dest.exists() else {}
        while True:
            time.sleep(3)
            for job in jobs:
                if job.done(): job.result()
            if not path.exists() or not (train/'results.csv').exists(): continue
            with (train/'results.csv').open() as f:
                rows=list(csv.DictReader(f,skipinitialspace=True))
            if not rows: continue
            ep=int(rows[-1]['epoch'])
            if ep>max(TARGETS) or (RUNS/name/'summary.json').exists(): break
            if ep not in TARGETS or str(ep) in history or time.time()-path.stat().st_mtime<2: continue
            # last.pt is rewritten in place. Ignore an incomplete read and retry on the same epoch.
            before=path.stat()
            try:
                ckpt=torch.load(path,map_location='cpu',weights_only=False)
            except (OSError, EOFError, RuntimeError) as exc:
                print(f'Retrying checkpoint {name} epoch {ep}: {exc}',flush=True)
                continue
            after=path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                continue
            if ckpt['epoch']+1!=ep: continue
            ema=ckpt['ema']
            del ckpt
            snapshot=dest.parent/f'.cpu_ema_{ep}.pt'
            pending=snapshot.with_suffix('.partial')
            torch.save(ema,pending)
            pending.replace(snapshot)
            del ema
            jobs.append(worker.submit(replay,snapshot,dest,ep,float(rows[-1]['val/cls_loss']),batches))
            history[str(ep)]=True
            if ep==max(TARGETS): break

    worker.shutdown(wait=True)
    for job in jobs: job.result()


if __name__=='__main__':
    main()
