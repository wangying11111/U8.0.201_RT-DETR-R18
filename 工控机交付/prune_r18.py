"""Local offline RT-DETR-R18 pruning, no fine tuning; load trusted checkpoints only."""
from pathlib import Path
import argparse,json,hashlib,importlib.metadata,copy
import torch,torch.nn as nn, torch_pruning as tp
from ultralytics import RTDETR
from ultralytics.nn.modules import AIFI,RTDETRDecoder,Blocks,RepC3
from ultralytics.utils.torch_utils import get_flops

def inventory(m):
 out={}
 for name,mod in m.named_modules():
  if isinstance(mod,(Blocks,RepC3)):
   out[name]={'type':type(mod).__name__,'conv':{n:{'in':c.in_channels,'out':c.out_channels,'groups':c.groups} for n,c in mod.named_modules() if isinstance(c,nn.Conv2d)}}
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',required=True);p.add_argument('--output',required=True);p.add_argument('--rate',type=float,default=.2);args=p.parse_args()
 if not 0<args.rate<1:raise ValueError('rate must be between 0 and 1')
 torch.manual_seed(20261209);torch.set_num_threads(2)
 model=RTDETR(args.weights).model.cpu().float().eval();print('names',model.names,flush=True)
 assert all(not hasattr(block.branch2a,'forward_fuse_active') for st in model.modules() if isinstance(st,Blocks) for block in st.blocks)
 ignored_layers=[m for m in model.modules() if isinstance(m,(AIFI,RTDETRDecoder))];print('ignored_layers',[(i,type(m).__name__) for i,m in enumerate(model.model) if m in ignored_layers],flush=True)
 assert [(i,type(m).__name__) for i,m in enumerate(model.model) if m in ignored_layers]==[(9,'AIFI'),(26,'RTDETRDecoder')]
 assert all(hasattr(st.blocks[0].branch2a,'norm') for st in model.modules() if isinstance(st,Blocks)), 'expected unfused checkpoint'
 baseline=inventory(model);params0=sum(p.numel() for p in model.parameters());flops0=get_flops(model,640);print('before parameters',params0,'THOP GFLOPs',flops0,flush=True)
 for p in model.parameters():p.requires_grad_(True)
 x=torch.randn(1,3,640,640);print('building dependency graph on input',list(x.shape),flush=True)
 dg=tp.DependencyGraph().build_dependency(model,example_inputs=x,forward_fn=lambda m,x:m(x)[0],ignored_layers=ignored_layers,verbose=False)
 protected={z for m in ignored_layers for z in m.modules()};importance=tp.importance.MagnitudeImportance(p=2);targets=[]
 for name,mod in model.named_modules():
  if isinstance(mod,Blocks):
   for j,b in enumerate(mod.blocks):targets.append((name+f'.blocks.{j}.branch2a.conv',b.branch2a.conv))
  elif isinstance(mod,RepC3):targets.append((name+'.cv1.conv',mod.cv1.conv))
 operations=[]
 for name,layer in targets:
  n=layer.out_channels;count=int(n*args.rate)
  if count<1:continue
  group=dg.get_pruning_group(layer,tp.prune_conv_out_channels,idxs=list(range(n)))
  if any(dep.target.module in protected for dep,idx in group):raise RuntimeError('protected layer dependency: '+name)
  imp=importance(group)
  if imp is None or len(imp)!=n or not torch.isfinite(imp).all():raise RuntimeError('invalid importance '+name)
  ids=torch.argsort(imp)[:count].tolist();group=dg.get_pruning_group(layer,tp.prune_conv_out_channels,idxs=ids)
  if not dg.check_pruning_group(group):raise RuntimeError('unsafe group '+name)
  print('PRUNE',name,'channels',n,'remove',len(ids),flush=True);group.prune();operations.append({'layer':name,'channels_before':n,'removed':len(ids),'indices':ids})
 for p in model.parameters():p.requires_grad_(False)
 model.eval()
 with torch.no_grad():y=model(x)[0]
 if not torch.isfinite(y).all():raise RuntimeError('nonfinite output')
 print('unfused pruned forward OK',list(y.shape),'finite',bool(torch.isfinite(y).all()),flush=True)
 params1=sum(p.numel() for p in model.parameters());flops1=get_flops(model,640);print('after parameters',params1,'THOP GFLOPs',flops1,flush=True)
 if not flops0 or not flops1:raise RuntimeError('THOP failed; not claiming FLOPs')
 after=inventory(model);out=Path(args.output);torch.save({'model':model,'train_args':{'task':'detect'},'ema':None,'pruning':'TP dependency group L2 magnitude; no finetune'},out)
 detail={'checkpoint_source':str(Path(args.weights).resolve()),'checkpoint_sha256':hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),'pruning_rate_per_selected_root':args.rate,'method':'torch-pruning DependencyGraph group MagnitudeImportance L2; selected BasicBlock branch2a and RepC3 cv1 outputs; floor(rate * channels); other roots retained','torch_pruning_distribution':importlib.metadata.version('torch-pruning'),'torch_pruning_module_version':tp.__version__,'ignored_layers':[{'index':9,'type':'AIFI'},{'index':26,'type':'RTDETRDecoder'}],'params_before':params0,'params_after':params1,'flops_method':'Ultralytics get_flops: thop.profile(deepcopy(unfused model).eval(), 1x3x640x640), THOP MACs × 2; unsupported ops not counted','gflops_before':flops0,'gflops_after':flops1,'output_shape':list(y.shape),'no_finetune':True,'channel_inventory_before':baseline,'channel_inventory_after':after,'operations':operations}
 out.with_suffix('.pruning.json').write_text(json.dumps(detail,ensure_ascii=False,indent=2));print('saved',out,flush=True)
if __name__=='__main__':main()
