import copy,json,math,sys,contextlib,io
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.optimize import linear_sum_assignment
D=Path(__file__).resolve().parent; g=json.loads((D/'val_gt.json').read_text()); predictions=json.loads((D/'inference/r18_val/predictions.json').read_text());mapping={x['id']:i+1 for i,x in enumerate(g['images'])};
# The pinned custom-data validators export model class indices with different offsets.
# Ground truth from yolo_to_coco.py always uses the original 0-based model indices.
if [c['id'] for c in g['categories']] != [0, 1, 2] or [c['name'] for c in g['categories']] != ['immature', 'half', 'ripe']:
    raise ValueError('Unexpected category mapping in validation ground truth')
offset = {'yolov8m': 0, 'yolov10m': 1}[D.name]
for prediction in predictions:
    index = prediction['category_id'] - offset
    if index not in (0, 1, 2):
        raise ValueError(f"Unexpected prediction category ID {prediction['category_id']} for {D.name}")
    prediction['category_id'] = index
for r in predictions:
 if r['image_id'] not in mapping:raise ValueError('prediction ID mismatch '+str(r['image_id']))
for x in g['images']:x['original_id']=x['id'];x['id']=mapping[x['id']]
for x in g['annotations']:x['image_id']=mapping[x['image_id']]
for x in predictions:x['image_id']=mapping[x['image_id']]
with contextlib.redirect_stdout(io.StringIO()):
 coco=COCO();coco.dataset=g;coco.createIndex();dt=coco.loadRes(predictions)
 names={c['id']:c['name'] for c in g['categories']};imgs={x['id']:x for x in g['images']}
 def run(ids):
  ev=COCOeval(coco,dt,'bbox');ev.params.imgIds=ids;ev.params.maxDets=[1,10,100];ev.evaluate();ev.accumulate();ev.summarize();return ev
 def mean_valid(a):
  a=np.array(a);a=a[a>=0];return float(a.mean()) if a.size else None
 def extract(ev):
  keys=['AP','AP50','AP75','AP_S','AP_M','AP_L','AR1','AR10','AR100','AR_S','AR_M','AR_L'];return {k:(None if v<0 else float(v)) for k,v in zip(keys,ev.stats)}
 ids=list(imgs); all_ev=run(ids); whole=extract(all_ev);lights={}; groups=defaultdict(list)
 for im in imgs.values():groups[Path(im['file_name']).stem.rsplit('_',1)[0]].append(im['id'])
 for light,subset in groups.items():lights[light]={'images':len(subset),'coco':extract(run(subset))}
 categories={}
 for i,c in enumerate(all_ev.params.catIds):
  pr=all_ev.eval['precision'];categories[names[c]]={'gt':sum(a['category_id']==c for a in g['annotations']),'AP':mean_valid(pr[:,: ,i,0,2]),'AP50':mean_valid(pr[0,:,i,0,2])}
 # COCO class-aware matching at IoU .50, area all, maxDets=100. Scores threshold after matching.
 def counts(ev):
  out=defaultdict(lambda:Counter())
  for e in ev.evalImgs:
   if e is None or e['aRng']!=ev.params.areaRng[0] or e['maxDet']!=100:continue
   name=names[e['category_id']]; scores=np.asarray(e['dtScores']);valid=(scores>=0.25)&(~np.asarray(e['dtIgnore'][0],dtype=bool)); tp=int(((np.asarray(e['dtMatches'][0])>0)&valid).sum());fp=int(((np.asarray(e['dtMatches'][0])==0)&valid).sum());gt=int((~np.asarray(e['gtIgnore'],dtype=bool)).sum());out[name].update(tp=tp,fp=fp,gt=gt)
  def pack(c):
   tp=c['tp'];fp=c['fp'];gt=c['gt'];return {'TP':tp,'FP':fp,'FN':gt-tp,'GT':gt,'P':tp/(tp+fp) if tp+fp else None,'R':tp/gt if gt else None}
  out={k:pack(v) for k,v in out.items()};tot=Counter()
  for v in out.values():tot.update(tp=v['TP'],fp=v['FP'],gt=v['GT'])
  return {'micro':pack(tot),'per_class':out}
 class_counts=counts(all_ev)
 for name in categories:categories[name].update(class_counts['per_class'][name])
 for light,subset in groups.items():lights[light]['point_counts']=counts(run(subset))
# class-agnostic score-ordered greedy IoU matching for confusion, independent of COCO category-aware matching.
annotations=defaultdict(list);dets=defaultdict(list)
for a in g['annotations']:annotations[a['image_id']].append(a)
for d in predictions:
 if d['score']>=0.25:dets[d['image_id']].append(d)
def iou(a,b):
 ax,ay,aw,ah=a;bx,by,bw,bh=b;inter=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by));return inter/(aw*ah+bw*bh-inter+1e-12)
mat=np.zeros((4,4),dtype=int);miss=defaultdict(Counter);errors=[]
for image_id in ids:
 gt=annotations[image_id];ds=sorted(dets[image_id],key=lambda x:-x['score'])[:100];avail=set(range(len(gt)));light=Path(imgs[image_id]['file_name']).stem.rsplit('_',1)[0]
 for d in ds:
  best=max(avail,key=lambda i:iou(gt[i]['bbox'],d['bbox'])) if avail else None
  if best is not None and iou(gt[best]['bbox'],d['bbox'])>=.5:
   a=gt[best];avail.remove(best);mat[a['category_id'],d['category_id']]+=1
   if a['category_id']!=d['category_id']:errors.append({'image':imgs[image_id]['file_name'],'type':'misclassification','true':names[a['category_id']],'pred':names[d['category_id']],'iou':iou(a['bbox'],d['bbox']),'score':d['score'],'gt_bbox':a['bbox']})
  else:mat[3,d['category_id']]+=1
 for i in avail:
  a=gt[i];mat[a['category_id'],3]+=1;area=a['area'];size='small' if area<32**2 else 'medium' if area<96**2 else 'large';miss[light][names[a['category_id']]+'_'+size]+=1;errors.append({'image':imgs[image_id]['file_name'],'type':'unmatched_gt','true':names[a['category_id']],'size':size,'gt_bbox':a['bbox']})
out={'protocol':{'split':'val only','predictions_floor':0.001,'report_confidence':0.25,'iou':0.5,'max_dets':100,'pr':'COCOeval class-aware matches, fixed threshold; micro aggregated across classes','confusion':'class-agnostic score-ordered greedy IoU >= 0.5; rows GT, columns prediction; unmatched shown as background; different matching from COCO','scale':'COCO original image bbox area <32², 32²..96², >=96² pixels; COCO boundaries may include equal endpoints','annotation':'native converter removes exact duplicate YOLO label rows','note':'F1 threshold and previously reported recall use different confidence/averaging; not directly comparable'},'whole_coco':whole,'overall_point_counts':class_counts,'lights':lights,'categories':categories,'confusion':{'labels':list(names.values())+['background'],'matrix':mat.tolist()},'unmatched_gt_by_light_class_size':miss,'errors':errors}
out['protocol']['prediction_category_id_offset'] = offset
(D/'diagnosis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,default=lambda x: x.item() if isinstance(x, np.generic) else str(x)));print(json.dumps({k:v for k,v in out.items() if k!='errors'},ensure_ascii=False,indent=2,default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
