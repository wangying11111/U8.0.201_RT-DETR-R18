import warnings,torch
from pathlib import Path
from ultralytics import RTDETR
from ultralytics.nn.modules import RTDETRDecoder
D=Path(__file__).resolve().parent;torch.set_num_threads(2)
for tag in ['r18_best','r18_pruned']:
 print('MODEL',tag,flush=True);m=RTDETR(str(D/(tag+'.pt'))).model.cpu().float().eval().fuse()
 for mod in m.modules():
  if isinstance(mod,RTDETRDecoder):mod.export=True;mod.dynamic=False;mod.format='onnx'
 tmp=D/(tag+'_warnings_tmp.onnx')
 with warnings.catch_warnings(record=True) as caught:
  warnings.simplefilter('always')
  torch.onnx.export(m,torch.zeros((1,3,640,640)),str(tmp),opset_version=17,do_constant_folding=True,input_names=['images'],output_names=['output0'],dynamic_axes=None)
 for w in caught:print(type(w.message).__name__,str(w.message),flush=True)
 print('warning_count',len(caught),flush=True);tmp.unlink()
