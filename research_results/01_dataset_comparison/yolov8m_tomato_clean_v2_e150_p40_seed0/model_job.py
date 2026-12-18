from pathlib import Path
import sys
import subprocess
import time
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import yaml_load

root = Path(__file__).resolve().parents[2]
exp = Path(__file__).resolve().parent
model_name, action = sys.argv[1:]
model_dir = exp / model_name
run = model_dir / 'runs' / model_name
print('Framework', ultralytics.__version__, ultralytics.__file__, flush=True)
if action == 'train':
    if model_name == 'yolov10m':
        weights = exp / 'weights/yolov10m.pt'
        if not weights.exists():
            temporary = weights.with_suffix('.download')
            url = 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10m.pt'
            for attempt in range(30):
                print('Downloading official YOLOv10m weights, attempt', attempt + 1, flush=True)
                result = subprocess.run(['curl', '-fL', '--connect-timeout', '20', '--max-time', '180', '-o', str(temporary), url])
                if result.returncode == 0 and temporary.stat().st_size > 1_000_000:
                    temporary.replace(weights)
                    break
                temporary.unlink(missing_ok=True)
                time.sleep(60)
            else:
                raise RuntimeError('Official YOLOv10m weights unavailable after repeated downloads')
    cfg = yaml_load(str(root / 'experiments/r18_tomato_clean_v2_e150_p40_seed0/train-r18.yaml'))
    cfg.update(data=str(root/'dataset/tomato_clean_v2/tomato_clean_v2.yaml'), device='0',
               project=str(model_dir/'runs'), name=model_name, exist_ok=False)
    YOLO(str(exp/'weights'/f'{model_name}.pt')).train(**cfg)
elif action == 'val':
    YOLO(str(run/'weights/best.pt')).val(data=str(root/'dataset/tomato_clean_v2/tomato_clean_v2.yaml'),
        split='val', imgsz=640, batch=8, workers=4, device='0', conf=0.001, iou=0.7,
        max_det=300, half=False, augment=False, rect=False, save_json=True, plots=True,
        project=str(model_dir/'inference'), name='r18_val', exist_ok=False)
else:
    raise ValueError(action)
