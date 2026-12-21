from tools.verify_chapter3 import RTDETRDetectionModel, VARIANT_REGISTRY, load_remapped_r18_weights
from pathlib import Path
import torch,copy
torch.manual_seed(0)
m=RTDETRDetectionModel(str(VARIANT_REGISTRY['iasffm'].yaml_path),nc=3,verbose=False)
load_remapped_r18_weights(m,Path('weights/rtdetr-r18.pt'),'iasffm',strict_verify=True,verbose=False)
m.nc=3
m.cuda().train()
ema=copy.deepcopy(m).eval()
opt=torch.optim.AdamW(m.parameters())
b=dict(img=torch.rand(8,3,800,800,device='cuda'),cls=torch.randint(3,(128,1),device='cuda').float(),bboxes=torch.rand(128,4,device='cuda')*.35+.1,batch_idx=torch.arange(8,device='cuda').repeat_interleave(16).float())
for _ in range(2):
 opt.zero_grad()
 loss,_=m.loss(b)
 assert torch.isfinite(loss)
 loss.backward()
 opt.step()
with torch.no_grad():
 y=ema(torch.rand(16,3,800,800,device='cuda'))[0]
 assert y.shape==(16,300,7) and torch.isfinite(y).all()
print('PASS 800',torch.cuda.max_memory_allocated()/2**30, torch.cuda.max_memory_reserved()/2**30)
