from pathlib import Path
import os,subprocess,time,csv,sys,json
ROOT=Path(__file__).resolve().parents[2];E=Path(__file__).resolve().parent;BASE=ROOT/'U8.0.201_RT-DETR-R18';DATA=ROOT/'dataset/tomato_clean/tomato_clean.yaml';PY='/home/esir/miniconda3/envs/RTdetr/bin/python';runname='r18_tomato_clean_ward_200_seed0';rundir=E/'runs/train'/runname
ENV=os.environ.copy();ENV.update(PYTHONPATH=str(BASE)+':'+str(BASE/'.test-deps'),YOLO_AUTOINSTALL='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1')
def run(cmd,log,cwd=BASE):
 print('RUN',cmd,flush=True)
 with (E/log).open('w') as f:subprocess.run(cmd,cwd=cwd,env=ENV,stdout=f,stderr=subprocess.STDOUT,check=True)
verification=json.loads((ROOT/'dataset/tomato_clean/verification.json').read_text())
if any(v['strict'] or v['loose'] for v in verification['cross_split'].values()):raise SystemExit('Final dataset verification failed')
print('Dataset verified; starting R18',flush=True)
run([PY,'-u',str(BASE/'train.py'),'--data',str(DATA),'--model',str(BASE/'weights/rtdetr-r18.pt'),'--epochs','200','--batch','8','--imgsz','640','--seed','0','--device','0','--project',str(E/'runs/train'),'--name',runname],'train.log')
best=rundir/'weights/best.pt';results=rundir/'results.csv'
if not best.exists() or not results.exists() or sum(1 for _ in results.open())<201:raise SystemExit('training did not complete 200 epochs or best.pt missing')
run([PY,str(BASE/'tools/yolo_to_coco.py'),'--data',str(DATA),'--split','val','--output',str(E/'val_gt.json')],'gt.log')
run([PY,str(BASE/'val.py'),'--weights',str(best),'--data',str(DATA),'--split','val','--device','0','--batch','8','--project',str(E/'inference'),'--name','r18_val'],'inference.log')
run([PY,str(E/'evaluate.py')],'evaluate.log',cwd=E)
run([PY,str(E/'write_report.py')],'report.log',cwd=E)
print('DIAGNOSIS DONE',E/'验证集诊断.md',flush=True)
run([PY,str(E/'publish_results.py')],'publish.log',cwd=E)
print('UPLOAD DONE',flush=True)
