"""Regression checks for the audited production failures, using real modules and isolated images."""
import copy
import json
import logging
import os
import subprocess
import sys
import tempfile
import types
import unittest
from datetime import timedelta
from pathlib import Path

os.environ['YOLO_AUTOINSTALL'] = 'false'

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml

from ultralytics import RTDETR, __baseline__
from ultralytics.models.rtdetr.predict import RTDETRPredictor
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.models.utils.ops import get_cdn_group
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.nn.modules import AIFI, RepC3
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import DEFAULT_CFG_DICT, LOGGER
from ultralytics.utils.metrics import Metric, compute_ap
from ultralytics.utils.ops import xywh2xyxy
from tools.evaluate_coco import evaluate
from tools.yolo_to_coco import convert

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml'
WEIGHTS = ROOT / 'weights/rtdetr-r18.pt'
torch.set_num_threads(2)
LOGGER.setLevel(logging.ERROR)


def batch(groups, size=160, device='cpu'):
    count = sum(groups)
    return dict(img=torch.rand(len(groups), 3, size, size, device=device),
                cls=torch.full((count, 1), 2., device=device),
                bboxes=torch.tensor([[.5, .5, .2, .2]], device=device).repeat(count, 1),
                batch_idx=torch.cat([torch.full((n,), float(i), device=device) for i, n in enumerate(groups)]))


def ddp_worker(rank, rendezvous, output_dir):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=2, init_method='file://' + rendezvous,
                            timeout=timedelta(seconds=45))
    try:
        model = RTDETRDetectionModel(str(CFG), nc=3, verbose=False)
        model.nc = 3
        model = torch.nn.parallel.DistributedDataParallel(model)
        losses = []
        for groups in ([[0, 0], [1, 0]] if rank == 0 else [[1, 0], [0, 0]]):
            model.zero_grad(set_to_none=True)
            loss, _ = model(batch(groups, size=96))
            loss.backward()
            if not loss.isfinite() or any(p.grad is None or not p.grad.isfinite().all() for p in model.parameters()):
                raise AssertionError('Missing/non-finite distributed gradient')
            losses.append(float(loss))
        Path(output_dir, f'ddp-rank{rank}.json').write_text(json.dumps(losses))
    finally:
        dist.destroy_process_group()


class InterruptedTraining(RuntimeError):
    pass


class BaselineRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='r18-regression-')
        cls.work = Path(cls.temp.name)
        cls.data_root = cls.work / 'dataset'
        for kind in ('images', 'labels'):
            (cls.data_root / kind / 'train').mkdir(parents=True)
        rng = np.random.default_rng(11)
        cls.image_paths = []
        for i, (stem, shape) in enumerate(zip(['000001', 'text-id', '000003', '000004'],
                                              [(120, 200, 3), (210, 130, 3), (160, 160, 3), (180, 150, 3)])):
            image = cls.data_root / 'images/train' / (stem + '.jpg')
            cv2.imwrite(str(image), rng.integers(0, 256, shape, dtype=np.uint8))
            (cls.data_root / 'labels/train' / (stem + '.txt')).write_text('' if i == 2 else '2 0.5 0.5 0.2 0.2\n')
            cls.image_paths.append(str(image))
        cls.data = cls.work / 'data.yaml'
        cls.data.write_text(yaml.safe_dump(dict(path=str(cls.data_root), train='images/train', val='images/train',
                                                test='images/train', names={0: 'a', 1: 'b', 2: 'c'})))
        cls.three = RTDETRDetectionModel(str(CFG), nc=3, verbose=False)
        cls.three.nc = 3
        cls.three.names = {0: 'a', 1: 'b', 2: 'c'}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_01_architecture_weights_and_640_prediction(self):
        wrapper = RTDETR(str(WEIGHTS))
        fresh = RTDETRDetectionModel(str(CFG), verbose=False).eval()
        fresh.load_state_dict(wrapper.model.state_dict(), strict=True)
        self.assertEqual(sum(p.numel() for p in fresh.parameters()), 20184208)
        self.assertEqual(len(fresh.state_dict()), 533)
        self.assertEqual(fresh.model[-1].denoising_class_embed.num_embeddings, 80)
        self.assertEqual(fresh.model[-1].num_decoder_layers, 3)
        self.assertEqual([m.cv1.conv.out_channels for m in fresh.model if isinstance(m, RepC3)], [128] * 4)
        with torch.inference_mode():
            output = fresh(torch.rand(1, 3, 640, 640))[0]
        self.assertEqual(tuple(output.shape), (1, 300, 84))
        self.assertTrue(output.isfinite().all())

    def test_02_constructor_fusion_and_rectangular_coordinates(self):
        self.assertTrue(self.three.training and all(m.training for m in self.three.model))
        self.assertTrue(self.three.model[-1].decoder.training)
        # Official Conv shares a stateless activation instance; check stateful modules, not its mode flag.
        self.assertTrue(all(m.training for m in self.three.modules()
                            if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.Dropout, torch.nn.MultiheadAttention))))
        # Trained scores avoid artificial top-k ties in a randomly initialized head.
        model = RTDETR(str(WEIGHTS)).model.eval()
        image = torch.rand(1, 3, 160, 160)
        with torch.inference_mode():
            before = model(image)[0]
            model.fuse(verbose=False).fuse(verbose=False)
            after = model(image)[0]
        torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)
        embedding = AIFI.build_2d_sincos_position_embedding(8, 5).view(5, 8, 256)
        torch.testing.assert_close(embedding[0, 0, :64], embedding[0, 7, :64])
        self.assertFalse(torch.equal(embedding[0, 0, :64], embedding[1, 0, :64]))
        anchors, _ = model.model[-1]._generate_anchors([(2, 4)])
        torch.testing.assert_close(anchors.sigmoid()[0, 0, :2], torch.tensor([.125, .25]))
        torch.testing.assert_close(anchors.sigmoid()[0, -1, :2], torch.tensor([.875, .75]))

    def test_03_denoising_positive_identity_and_noise_radius(self):
        groups = [1, 2, 0]
        target = dict(gt_groups=groups, cls=torch.tensor([0, 1, 2]),
                      bboxes=torch.tensor([[.5, .5, .2, .2]]).repeat(3, 1), batch_idx=torch.tensor([0, 1, 1]))
        embedding = torch.eye(3)
        values, boxes, mask, meta = get_cdn_group(target, 3, 300, embedding, num_dn=8,
                                                 cls_noise_ratio=0, box_noise_scale=0, training=True)
        for i, indices in enumerate(meta['dn_pos_idx']):
            expected = embedding[target['cls'][target['batch_idx'] == i]].repeat(meta['dn_num_group'], 1)
            torch.testing.assert_close(values[i, indices], expected)
            for j in range(1, meta['dn_num_group']):
                self.assertTrue(mask[indices[0], indices[j * groups[i]]]) if groups[i] else None
        self.assertEqual(meta['dn_pos_idx'][0].tolist(), [0, 4, 8, 12])
        torch.manual_seed(18)
        _, boxes, _, meta = get_cdn_group(target, 3, 300, embedding, num_dn=8,
                                          cls_noise_ratio=0, box_noise_scale=1, training=True)
        max_nums = max(groups)
        original = torch.tensor([.4, .4, .6, .6])
        for i, indices in enumerate(meta['dn_pos_idx']):
            if len(indices):
                positive_delta = (xywh2xyxy(boxes[i, indices].sigmoid()) - original).abs()
                negative_delta = (xywh2xyxy(boxes[i, indices + max_nums].sigmoid()) - original).abs()
                self.assertLessEqual(float(positive_delta.max()), .10001)
                self.assertGreaterEqual(float(negative_delta.max(-1).values.min()), .09999)
        self.assertEqual(get_cdn_group(None, 3, 300, embedding, training=True), (None, None, None, None))

    def test_04_empty_mixed_backward_and_small_input(self):
        for groups, size in [([0, 0], 160), ([1, 0], 96), ([1, 2], 160)]:
            model = copy.deepcopy(self.three).train()
            loss, parts = model.loss(batch(groups, size=size))
            loss.backward()
            self.assertTrue(loss.isfinite() and parts.isfinite().all())
            missing = [name for name, p in model.named_parameters() if p.grad is None]
            self.assertEqual(missing, [])
            self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))

    def test_05_predict_and_val_preserve_training_source(self):
        model = RTDETR(str(WEIGHTS))
        before = copy.deepcopy(model.model.state_dict())
        flags = [p.requires_grad for p in model.model.parameters()]
        model.predict(self.image_paths[:2], imgsz=160, device='cpu', save=False, verbose=False, max_det=3)
        model.val(data=str(self.data), imgsz=160, batch=2, workers=0, device='cpu', plots=False,
                  project=str(self.work), name='preserve-val', verbose=False)
        self.assertEqual(list(before), list(model.model.state_dict()))
        self.assertTrue(all(torch.equal(v, model.model.state_dict()[k]) for k, v in before.items()))
        self.assertEqual(flags, [p.requires_grad for p in model.model.parameters()])

    def test_06_tensor_tuple_filters_and_no_input_mutation(self):
        raw = torch.zeros(2, 4, 7)
        raw[..., :4] = torch.tensor([.5, .5, .2, .2])
        raw[..., 4:] = torch.tensor([[.1, .7, .2], [.1, .9, .1], [.8, .1, .1], [.1, .6, .2]])
        original = raw.clone()
        args = types.SimpleNamespace(conf=.2, classes=[1], max_det=2, imgsz=160)
        predictor = types.SimpleNamespace(args=args, model=types.SimpleNamespace(names={0: 'a', 1: 'b', 2: 'c'}),
                                         batch=(['a.jpg', 'b.jpg'],))
        images = [np.zeros((120, 180, 3), dtype=np.uint8)] * 2
        a = RTDETRPredictor.postprocess(predictor, raw, None, images)
        b = RTDETRPredictor.postprocess(predictor, (raw, None), None, images)
        for r, z in zip(a, b):
            torch.testing.assert_close(r.boxes.data, z.boxes.data)
            self.assertEqual(len(r.boxes), 2)
            self.assertTrue((r.boxes.cls == 1).all())
            torch.testing.assert_close(r.boxes.conf, torch.tensor([.9, .7]))
        validator = types.SimpleNamespace(args=args)
        outputs = RTDETRValidator.postprocess(validator, raw)
        self.assertEqual([len(x) for x in outputs], [2, 2])
        torch.testing.assert_close(raw, original)

    def test_07_coco_ids_conversion_perfect_empty_and_wrong_type(self):
        annotation = self.work / 'annotations.json'
        convert(self.data, 'test', annotation)
        ground_truth = json.loads(annotation.read_text())
        self.assertEqual(len(ground_truth['images']), 4)
        self.assertEqual([c['name'] for c in ground_truth['categories']], ['a', 'b', 'c'])
        records = []
        for ann in ground_truth['annotations']:
            obj = types.SimpleNamespace(class_map=list(range(3)), jdict=[])
            image = next(i for i in ground_truth['images'] if i['id'] == ann['image_id'])
            x, y, w, h = ann['bbox']
            DetectionValidator.pred_to_json(obj, torch.tensor([[x, y, x+w, y+h, 1., 2.]]), image['file_name'])
            records.extend(obj.jdict)
        predictions = self.work / 'perfect.json'
        predictions.write_text(json.dumps(records))
        result = evaluate(annotation, predictions, self.work / 'perfect-metrics.json')
        self.assertAlmostEqual(result['metrics']['AP50_95'], 1., places=6)
        self.assertIn(1, [p['image_id'] for p in records])
        predictions.write_text('[]')
        self.assertEqual(evaluate(annotation, predictions, self.work/'empty-metrics.json')['metrics']['AP50_95'], 0)
        records[0]['image_id'] = str(records[0]['image_id'])
        predictions.write_text(json.dumps(records))
        with self.assertRaises(ValueError):
            evaluate(annotation, predictions, self.work / 'bad.json')

    def test_08_ap_and_best_checkpoint_metric(self):
        ap = compute_ap(np.array([.5]), np.array([1.]))[0]
        self.assertAlmostEqual(ap, 51 / 101)
        self.assertEqual(compute_ap(np.array([1.]), np.array([1.]))[0], 1.)
        metric = Metric()
        metric.p, metric.r = np.array([1.]), np.array([1.])
        metric.all_ap = np.array([[1.] + [.2] * 9])
        self.assertAlmostEqual(metric.fitness(), metric.map)

    def test_09_official_accumulation_unfreeze_and_clipping(self):
        trainer = RTDETRTrainer(overrides=dict(model=str(CFG), data=str(self.data), device='cpu', batch=2,
                                               nbs=4, epochs=2, workers=0, plots=False, amp=False,
                                               project=str(self.work), name='setup', warmup_epochs=0))
        trainer.model = copy.deepcopy(self.three)
        for p in trainer.model.parameters():
            p.requires_grad = False
        trainer._setup_train(1)
        self.assertEqual(trainer.args.nbs, 4)
        self.assertEqual(trainer.accumulate, 2)
        self.assertTrue(all(p.requires_grad for p in trainer.model.parameters()))
        trainer.model = torch.nn.Linear(1, 1, bias=False)
        trainer.model.weight.data.zero_()
        trainer.model.weight.grad = torch.full_like(trainer.model.weight, 100.)
        trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=1.)
        trainer.ema = None
        trainer.optimizer_step()
        self.assertAlmostEqual(float(trainer.model.weight), -10., places=4)

    def test_10_real_predict_train_resume_val_workflow(self):
        model = RTDETR(str(WEIGHTS))
        model.predict(self.image_paths[:1], imgsz=160, device='cpu', save=False, verbose=False)
        self.assertEqual(len(model.model.state_dict()), 533)
        def interrupt_after_first_saved_epoch(trainer):
            if trainer.epoch == 0:
                raise InterruptedTraining('Simulated process interruption after writing last.pt')
        model.add_callback('on_fit_epoch_end', interrupt_after_first_saved_epoch)
        with self.assertRaises(InterruptedTraining):
            model.train(data=str(self.data), epochs=2, batch=2, nbs=4, workers=0, imgsz=160,
                        device='cpu', amp=False, plots=False, warmup_epochs=0, optimizer='AdamW', lr0=.0001,
                        project=str(self.work), name='workflow', mosaic=0, close_mosaic=0)
        checkpoint = self.work / 'workflow/weights/last.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.assertEqual(saved['baseline'], __baseline__)
        self.assertEqual(saved['epoch'], 0)
        self.assertTrue(saved['optimizer']['state'])
        resumed = RTDETR(str(checkpoint))
        resumed.train(data=str(self.data), resume=str(checkpoint), device='cpu')
        self.assertEqual(resumed.trainer.start_epoch, 1)
        self.assertEqual(resumed.trainer.epoch, 1)
        self.assertTrue(resumed.trainer.loss_items.isfinite().all())
        stats = resumed.val(data=str(self.data), imgsz=160, batch=2, device='cpu', plots=False,
                            save_json=True, project=str(self.work), name='final-val')
        self.assertTrue(all(np.isfinite(v) for v in stats.results_dict.values()))
        self.assertEqual(torch.load(checkpoint, map_location='cpu', weights_only=False)['baseline'], __baseline__)

    def test_11_two_rank_ddp_with_different_gt_counts(self):
        mp.spawn(ddp_worker, args=(str(self.work/'gloo-store'), str(self.work)), nprocs=2, join=True)
        self.assertTrue((self.work/'ddp-rank0.json').exists())
        self.assertTrue((self.work/'ddp-rank1.json').exists())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is not available')
    def test_12_cuda_amp_backward(self):
        model = copy.deepcopy(self.three).train().cuda()
        with torch.cuda.amp.autocast():
            loss, parts = model.loss(batch([1, 0], device='cuda'))
        loss.backward()
        self.assertTrue(loss.isfinite() and parts.isfinite().all())
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
        del model
        torch.cuda.empty_cache()

    def test_13_onnx_runtime_and_exported_model_api(self):
        import onnxruntime as ort
        model = RTDETR(str(WEIGHTS))
        model.model.pt_path = str(self.work / 'export-r18.pt')
        exported = model.export(imgsz=160, batch=1, device='cpu', format='onnx', opset=16,
                                simplify=False, dynamic=False)
        onnx_file = exported[0] if isinstance(exported, list) else exported
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(onnx_file, sess_options=options, providers=['CPUExecutionProvider'])
        image = torch.rand(1, 3, 160, 160)
        with torch.inference_mode():
            expected = model.model(image)[0].numpy()
        actual = session.run(None, {'images': image.numpy()})[0]
        np.testing.assert_allclose(expected, actual, rtol=2e-4, atol=2e-4)
        results = RTDETR(onnx_file).predict(self.image_paths[:1], imgsz=160, device='cpu',
                                           conf=0, max_det=3, verbose=False, save=False)
        self.assertEqual(len(results), 1)
        self.assertLessEqual(len(results[0].boxes), 3)
        stats = RTDETR(onnx_file).val(data=str(self.data), imgsz=160, batch=1, device='cpu',
                                     plots=False, project=str(self.work), name='onnx-val')
        self.assertTrue(all(np.isfinite(v) for v in stats.results_dict.values()))

    def test_14_command_line_training_evaluation_prediction_and_export(self):
        recipe = yaml.safe_load((ROOT/'configs/train-r18.yaml').read_text())
        recipe.update(nbs=2, plots=False, warmup_epochs=0, save_period=-1)
        recipe_file = self.work / 'cli-train.yaml'
        recipe_file.write_text(yaml.safe_dump(recipe))
        val_recipe = yaml.safe_load((ROOT/'configs/val.yaml').read_text())
        val_recipe.update(plots=False)
        val_file = self.work / 'cli-val.yaml'
        val_file.write_text(yaml.safe_dump(val_recipe))
        def run(script, *args):
            result = subprocess.run([sys.executable, str(ROOT/script), *map(str, args)], cwd=ROOT,
                                    capture_output=True, text=True, timeout=120)
            if result.returncode:
                self.fail(f'{script} exited {result.returncode}\n{result.stdout[-3000:]}\n{result.stderr[-5000:]}')
        run('train.py', '--data', self.data, '--cfg', recipe_file, '--device', 'cpu', '--epochs', 1,
            '--imgsz', 160, '--batch', 2, '--workers', 0, '--project', self.work, '--name', 'cli-train')
        checkpoint = self.work / 'cli-train/weights/best.pt'
        self.assertTrue(checkpoint.exists())
        run('val.py', '--weights', checkpoint, '--data', self.data, '--cfg', val_file, '--device', 'cpu',
            '--imgsz', 160, '--batch', 2, '--workers', 0, '--project', self.work, '--name', 'cli-val')
        self.assertTrue((self.work/'cli-val/metrics.json').exists())
        run('tools/yolo_to_coco.py', '--data', self.data, '--split', 'test', '--output', self.work/'cli-gt.json')
        run('tools/evaluate_coco.py', '--annotations', self.work/'cli-gt.json',
            '--predictions', self.work/'cli-val/predictions.json', '--output', self.work/'cli-coco.json')
        self.assertEqual(json.loads((self.work/'cli-coco.json').read_text())['images'], 4)
        run('get_FPS.py', '--weights', checkpoint, '--device', 'cpu', '--imgsz', 160,
            '--warmup', 1, '--iterations', 2, '--output', self.work/'cli-fps.json')
        self.assertGreater(json.loads((self.work/'cli-fps.json').read_text())['latency_batch_ms'], 0)
        run('export.py', '--weights', checkpoint, '--format', 'onnx', '--imgsz', 160, '--device', 'cpu')
        exported = checkpoint.with_suffix('.onnx')
        self.assertTrue(exported.exists())
        run('detect.py', '--weights', exported, '--source', self.image_paths[0], '--device', 'cpu',
            '--imgsz', 160, '--max-det', 3, '--project', self.work, '--name', 'cli-predict')
        self.assertTrue((self.work/'cli-predict'/Path(self.image_paths[0]).name).exists())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is not available')
    def test_15_cuda_fp32_training_and_validation_recipe(self):
        model = RTDETR(str(WEIGHTS))
        model.train(data=str(self.data), epochs=1, batch=2, nbs=4, workers=0, imgsz=160,
                    device='0', amp=False, plots=False, warmup_epochs=0, optimizer='AdamW', lr0=.0001,
                    project=str(self.work), name='cuda-fp32', mosaic=0, close_mosaic=0)
        self.assertFalse(model.trainer.amp)
        self.assertFalse(model.trainer.validator.args.half)
        self.assertTrue(model.trainer.loss_items.isfinite().all())
        self.assertEqual(next(model.model.parameters()).dtype, torch.float32)


if __name__ == '__main__':
    unittest.main()
