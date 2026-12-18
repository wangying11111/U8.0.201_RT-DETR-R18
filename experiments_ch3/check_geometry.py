import subprocess, random
from pathlib import Path
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.utils import ops, yaml_load
import ultralytics.models.rtdetr.val as geo
from experiments_ch3.run_ch3_queue import ROOT, RECIPE_MAP
from experiments_ch3.common_eval import verify_dataset_v2

def check():
    frozen = yaml_load(RECIPE_MAP['baseline'])
    for key, vals in [('mild',[.005,.2,.3]),('zero',[0.,0.,.3])]:
        cfg = yaml_load(ROOT/f'configs/train-r18-v2-hsv-{key}.yaml')
        assert cfg == dict(frozen, **dict(zip(('hsv_h','hsv_s','hsv_v'),vals)))
    path = ROOT.parent/'dataset/tomato_clean_v2'
    verify_dataset_v2(path,path/'tomato_clean_v2.yaml')
    data = yaml_load(path/'tomato_clean_v2.yaml')
    old = {'__name__':'legacy'}
    exec(subprocess.check_output(['git','show','5b1a081:ultralytics/models/rtdetr/val.py']),old)
    def dataset(cls, aug=False, **kw):
        return cls(img_path=str(path/data['val']),imgsz=640,batch_size=8,augment=aug,
                   hyp=get_cfg(overrides=frozen),rect=False,data=data,**kw)
    for aug in (False,True):
        def sample(cls):
            random.seed(0); np.random.seed(0); torch.manual_seed(0)
            ds=dataset(cls,aug)
            return [ds[i] for i in range(8)]
        for a,b in zip(sample(old['RTDETRDataset']),sample(geo.RTDETRDataset)):
            for k in ('img','bboxes','cls','batch_idx'):
                assert torch.equal(a[k],b[k])
    print('Legacy train/val byte comparison passed on 8 samples each')
    ds=dataset(geo.RTDETRDataset,letterbox=True)
    worst=n=0
    for i in range(len(ds)):
        a=ds[i]
        assert a['ori_shape']==(720,1280) and a['ratio_pad']==((.5,.5),(0,140)),a['ratio_pad']
        assert (a['img'][:,:140]==114).all() and (a['img'][:,-140:]==114).all()
        b=ds.collate_fn([a])
        truth=ops.xywh2xyxy(torch.tensor(ds.labels[i]['bboxes'],dtype=torch.double))*torch.tensor([1280,720]*2)
        ops.clip_boxes(truth,(720,1280))
        result=geo.restore_boxes(ops.xywh2xyxy(b['bboxes'])*640,b,0)
        if len(truth): worst=max(worst,(result-truth).abs().max().item())
        n+=len(truth)
    print('Round-trip',len(ds),n,worst,'px')
    assert (len(ds),n)==(385,3582) and worst<1e-4
    # Inject a known box through the production metric and JSON path.
    from types import SimpleNamespace
    validator=object.__new__(geo.RTDETRValidator)
    validator.args=SimpleNamespace(imgsz=640,single_cls=False,plots=False,save_json=True,save_txt=False)
    validator.niou=10
    validator.device='cpu'
    validator.seen=0
    validator.jdict=[]
    validator.stats=[]
    validator.class_map=list(range(3))
    validator.iouv=torch.linspace(.5,.95,10)
    geo.LETTERBOX=True
    try:
        pred=torch.cat([ops.xywh2xyxy(b['bboxes'])*640,torch.ones_like(b['cls']),b['cls']],1)
        validator.update_metrics([pred],b)
        assert validator.stats[0][0].all()
        target=truth.clone()
        target[:,2:]-=target[:,:2]
        err=(torch.tensor([x['bbox'] for x in validator.jdict],dtype=torch.double)-target).abs().max()
        assert err < .000501,err
        print('JSON after rounding',float(err))
    finally:
        geo.LETTERBOX=False
    train=dataset(geo.RTDETRDataset,True,letterbox=True)
    assert train[0]['img'].shape==(3,640,640)
if __name__=='__main__':
    check()
