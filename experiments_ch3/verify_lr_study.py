"""CPU check of LR grouping, resume schedule and six-column CSV plotting."""
import csv
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.optim.lr_scheduler import LambdaLR
from train_ch3 import Ch3RTDETRTrainer
from tools.ch3_weight_remap import VARIANT_REGISTRY, load_remapped_r18_weights
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import yaml_load
from ultralytics.utils.plotting import plot_results
from experiments_ch3.common_eval import parse_results_csv
from experiments_ch3.run_ch3_queue import RECIPE_MAP


def verify(root):
    base = yaml_load(RECIPE_MAP['baseline'])
    for key, wanted in [('lr1', {}), ('lr2', {'lr0': 5e-5}), ('lr3', {'cos_lr': True, 'patience': 80, 'epochs': 80})]:
        assert yaml_load(RECIPE_MAP[key]) == dict(base, **wanted)
    assert base['warmup_bias_lr'] == 0 and base['lrf'] == .01
    model = RTDETRDetectionModel(str(VARIANT_REGISTRY['iasffm'].yaml_path), nc=3, verbose=False)
    load_remapped_r18_weights(model, root/'weights/rtdetr-r18.pt', 'iasffm', strict_verify=True, verbose=False)
    trainer = object.__new__(Ch3RTDETRTrainer)
    def build(mult):
        trainer.backbone_lr_mult = mult
        return trainer.build_optimizer(model, 'AdamW', base['lr0'], base['momentum'], base['weight_decay'])
    uniform, split = build(1), build(.1)
    names = {id(p): name for name,p in model.named_parameters() if p.requires_grad}
    def mapped(opt):
        return {names[id(p)]: (g['lr'], g['weight_decay'], g['betas'],g['eps']) for g in opt.param_groups
                for p in g['params'] if p.requires_grad}
    u,v = mapped(uniform),mapped(split)
    assert u.keys() == v.keys() == set(names.values()) and len(split.param_groups) == 6
    for name,(lr,*other) in u.items():
        n=int(name.split('.')[1])
        assert v[name]==(lr*(.1 if n<8 else 1.),*other)
    assert sum(len(g['params']) for g in split.param_groups)==len(v)
    print('Six groups by tensor count:',[len(g['params']) for g in split.param_groups])
    lf = lambda x: (1-x/150)*.99+.01
    s = LambdaLR(split,lf)
    s.last_epoch=-1
    # Adam moments for one parameter from each group and the LR schedule across a checkpoint boundary.
    for g in split.param_groups:
        p=g['params'][0]
        p.grad=torch.ones_like(p)
    for _ in range(41):
        split.step()
        s.step()
    ckpt=deepcopy(split.state_dict())
    resumed=build(.1)
    rs=LambdaLR(resumed,lf)
    resumed.load_state_dict(ckpt)
    rs.last_epoch=40
    for _ in range(7):
        assert [g['lr'] for g in split.param_groups]==[g['lr'] for g in resumed.param_groups]
        split.step()
        s.step()
        resumed.step()
        rs.step()
    path = next((root/'runs_ch3/r18_iasffm_baseline_seed0/train').glob('*/results.csv'))
    rows = parse_results_csv(path)
    for r in rows:
        r.update({f'lr/pg{i+3}': float(r[f'lr/pg{i}'])*.1 for i in range(3)})
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'results.csv'
        with path.open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        assert len(parse_results_csv(path)[-1])==17
        plot_results(file=str(path))
        assert (path.parent/'results.png').stat().st_size>10000
    print('PASS: YAML diffs, parameter coverage, decay/betas/eps, six LR trajectories after resume, CSV and results.png.')


if __name__=='__main__':
    import sys
    verify(Path(sys.argv[1]).resolve())
