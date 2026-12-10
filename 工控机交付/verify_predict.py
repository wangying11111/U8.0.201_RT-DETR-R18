from pathlib import Path
import json,numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import RTDETR
D=Path(__file__).resolve().parent;sample=sorted((D.parent/'dataset/tomato/images/val').glob('*.png'))[0];out={}
for tag in ['r18_best','r18_pruned']:
 vals=[]
 for ext in ['pt','onnx']:
  m=RTDETR(str(D/(tag+'.'+ext)));r=m.predict(source=str(sample),imgsz=640,device='cpu',conf=.25,max_det=300,verbose=False)[0];vals.append(r.boxes.data.cpu().numpy());print(tag,ext,'detections',len(vals[-1]),'names',r.names,flush=True)
 a,b=vals
 if len(a)!=len(b):raise ValueError('detection count differs')
 if len(a):
  cost=np.abs(a[:,None,:4]-b[None,:,:4]).sum(-1);i,j=linear_sum_assignment(cost);matches={'max_box_abs_pixels':float(np.abs(a[i,:4]-b[j,:4]).max()),'max_conf_abs':float(np.abs(a[i,4]-b[j,4]).max()),'class_agreement':float((a[i,5]==b[j,5]).mean()),'count':len(a)}
 else:matches={'count':0}
 out[tag]=matches
 print(tag,json.dumps(matches),flush=True)
 if len(a) and (matches['class_agreement']!=1 or matches['max_box_abs_pixels']>.1 or matches['max_conf_abs']>.001):raise ValueError('decoded detection mismatch')
(D/'predict_verification.json').write_text(json.dumps({'sample':str(sample),'iou':'no NMS; public RTDETR.predict', 'confidence':.25,'results':out},indent=2,ensure_ascii=False))
