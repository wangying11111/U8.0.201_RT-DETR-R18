from pathlib import Path
import json,hashlib,importlib.metadata,copy,cv2,numpy as np,onnx,onnxruntime as ort,torch
from scipy.optimize import linear_sum_assignment
from ultralytics import RTDETR
from ultralytics.nn.modules import RTDETRDecoder
ROOT=Path(__file__).resolve().parent;repo=ROOT.parent;torch.set_num_threads(2);np.random.seed(42)
sample=sorted((repo/'dataset/tomato/images/val').glob('*.png'))[0];raw=cv2.imread(str(sample));assert raw is not None
real=cv2.resize(raw,(640,640),interpolation=cv2.INTER_LINEAR)[:,:,::-1].transpose(2,0,1).copy()[None].astype(np.float32)/255
rng=np.random.default_rng(20261209);inputs={'synthetic_uniform':rng.random((1,3,640,640),dtype=np.float32),'real_val_stretched_rgb':real};result={'sample':str(sample),'preprocessing':'OpenCV BGR input; direct warp resize 640x640 INTER_LINEAR; BGR->RGB; CHW NCHW float32 /255; no letterbox','models':{}}
for tag in ['r18_best','r18_pruned']:
 path=ROOT/(tag+'.onnx');graph=onnx.load(str(path));onnx.checker.check_model(graph,full_check=True);opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1;session=ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider']);model=RTDETR(str(ROOT/(tag+'.pt'))).model.cpu().float().eval().fuse()
 for mod in model.modules():
  if isinstance(mod,RTDETRDecoder):mod.export=True;mod.dynamic=False;mod.format='onnx'
 model.eval();res={'onnx_input':[{'name':i.name,'shape':i.shape,'type':i.type} for i in session.get_inputs()],'onnx_output':[{'name':i.name,'shape':i.shape,'type':i.type} for i in session.get_outputs()],'opsets':[(x.domain,x.version) for x in graph.opset_import],'nodes_gridsample':sum(n.op_type=='GridSample' for n in graph.graph.node),'external_data':any(t.data_location==onnx.TensorProto.EXTERNAL for t in graph.graph.initializer),'samples':{}}
 for name,arr in inputs.items():
  with torch.inference_mode():p=model(torch.from_numpy(arr)).detach().numpy()
  o=session.run(None,{session.get_inputs()[0].name:arr})[0];diff=np.abs(p-o);ps=p[0,:,4:].argmax(-1);os=o[0,:,4:].argmax(-1);pm=p[0,:,4:].max(-1);om=o[0,:,4:].max(-1);mask=(pm>.25)|(om>.25)
  cost=np.abs(p[0,:,None,:]-o[0,None,:,:]).sum(axis=-1);ii,jj=linear_sum_assignment(cost);aligned=np.abs(p[0,ii]-o[0,jj]);res['samples'][name]={'matched_max_abs':float(aligned.max()),'matched_mean_abs':float(aligned.mean()),'query_order_changes':int((ii!=jj).sum()),'matched_allclose_rtol_2e-4_atol_2e-4':bool(np.allclose(p[0,ii],o[0,jj],rtol=2e-4,atol=2e-4)),'shape_torch':list(p.shape),'shape_onnx':list(o.shape),'max_abs':float(diff.max()),'mean_abs':float(diff.mean()),'allclose_rtol_2e-4_atol_2e-4':bool(np.allclose(p,o,rtol=2e-4,atol=2e-4)),'finite':bool(np.isfinite(p).all() and np.isfinite(o).all()),'class_agreement_all_queries':float((ps==os).mean()),'class_agreement_conf_gt_0_25':float((ps[mask]==os[mask]).mean()) if mask.any() else None,'num_queries_conf_gt_0_25_union':int(mask.sum())}
 print(tag,json.dumps(res,ensure_ascii=False),flush=True);result['models'][tag]=res
(ROOT/'onnx_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));
if any(not s['finite'] or not s['matched_allclose_rtol_2e-4_atol_2e-4'] for r in result['models'].values() for s in r['samples'].values()):raise SystemExit('ERROR: finite or permutation-matched numerical tolerance check failed')
