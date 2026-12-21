"""Short validation probe using the original R18 seed1 training entry and schedule."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parent/'U8.0.201_RT-DETR-R18'
import tempfile, subprocess
snapshot=tempfile.TemporaryDirectory(prefix='p1_source_')
src=Path(snapshot.name)
archive=subprocess.check_output(['git','-C',str(ROOT),'archive','e4cfdd05c4a2de9c4e6b77c0329e23f7b3f57dd9','ultralytics'])
subprocess.run(['tar','-x','-C',str(src)],input=archive,check=True)
sys.path.insert(0,str(src))
import torch
import ultralytics
from ultralytics.data import build
from ultralytics import RTDETR
from ultralytics.utils import RANK
from ultralytics.models.yolo.detect import train as detect
OLD=ROOT.parent/'experiments/r18_tomato_clean_v2_e150_p40_seed1'
DATA=ROOT.parent/'dataset/tomato_clean_v2'
OUT=ROOT/'runs_ch3/p1'
BASE=6148914691236517205+RANK
native=build.InfiniteDataLoader

def loader(mode,**kwargs):
    if kwargs['shuffle']:
        assert kwargs['sampler'] is None and kwargs['generator'].initial_seed()==BASE
        if mode=='A':
            # PyTorch draws the worker base seed before sampling the first permutation.
            g=torch.Generator().manual_seed(BASE+1)
            torch.empty((),dtype=torch.int64).random_(generator=g)
            kwargs.update(shuffle=False,sampler=torch.utils.data.RandomSampler(kwargs['dataset'],generator=g))
        elif mode=='B':
            kwargs['generator'].manual_seed(BASE+1)
    return native(**kwargs)

def probe(mode):
    # Use the actual loader and workers. Index and worker seed are both observed.
    class Probe:
        def __len__(self): return 3105
        def __getitem__(self,i):return i,torch.initial_seed() % 2**32
    build.InfiniteDataLoader=lambda **kw:loader(mode,**kw)
    d=build.build_dataloader(Probe(),8,4,True,-1)
    ids,workers=zip(*[(i,w) for i,w in d])
    digest=lambda a:hashlib.sha256(torch.cat(a).numpy().tobytes()).hexdigest()
    return digest(ids),digest(workers)

def stop(t):
    if t.epoch==19:t.stop=True

def main():
    assert Path(ultralytics.__file__).resolve().is_relative_to(src) and RANK==-1
    assert detect.build_dataloader is build.build_dataloader
    mode=sys.argv[1]
    assert mode in ('A','B','check')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    verify=json.loads((DATA/'verification.json').read_text())
    assert sha(DATA/'manifest.csv')==verify['manifest_sha256'] and sha(DATA/'tomato_clean_v2.yaml')==verify['yaml_sha256']
    weights=REPO/'weights/rtdetr-r18.pt'
    assert sha(weights)=='affb57b26437de40c3a25bf1958b23cb3e9bff47570312f5335a0429df460452'
    if mode=='check':
        a,b,c=[probe(x) for x in ('original','A','B')]
        assert a[0]!=b[0]==c[0] and a[1]==b[1]!=c[1]
        print('PASS',a,b,c)
        OUT.mkdir(exist_ok=True,parents=True)
        (OUT/'loader_check.json').write_text(json.dumps(dict(original=a,A=b,B=c),indent=2))
        return
    name=f'r18_p1{mode.lower()}_seed1'
    assert (OUT/'loader_check.json').exists() and not (OUT/name).exists()
    build.InfiniteDataLoader=lambda **kw:loader(mode,**kw)
    model=RTDETR(str(weights))
    model.add_callback('on_fit_epoch_end',stop)
    model.train(cfg=str(OLD/'train-r18.yaml'),data=str(DATA/'tomato_clean_v2.yaml'),device='0',project=str(OUT),name=name,save_period=-1)
if __name__=='__main__':main()
