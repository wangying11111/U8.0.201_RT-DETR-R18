# Ultralytics YOLO 🚀, AGPL-3.0 license

from pathlib import Path

import torch

from ultralytics.data import YOLODataset
from ultralytics.data.augment import Compose, Format, LetterBox, v8_transforms
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import colorstr, ops

__all__ = 'RTDETRValidator',  # tuple or list


# CLI processes opt in before building either trainer or standalone validator.
LETTERBOX = False


def restore_boxes(boxes, batch, si):
    return ops.scale_boxes(batch['img'].shape[-2:], boxes, batch['ori_shape'][si],
                           ratio_pad=batch['ratio_pad'][si])


class RTDETRDataset(YOLODataset):
    """
    Real-Time DEtection and TRacking (RT-DETR) dataset class extending the base YOLODataset class.

    This specialized dataset class is designed for use with the RT-DETR object detection model and is optimized for
    real-time detection and tracking tasks.
    """

    def __init__(self, *args, data=None, letterbox=None, **kwargs):
        """Initialize the RTDETRDataset class by inheriting from the YOLODataset class."""
        self.letterbox = LETTERBOX if letterbox is None else letterbox
        super().__init__(*args, data=data, use_segments=False, use_keypoints=False, **kwargs)

    # NOTE: add stretch version load_image for RTDETR mosaic
    def load_image(self, i, rect_mode=False):
        """Loads 1 image from dataset index 'i', returns (im, resized hw)."""
        return super().load_image(i=i, rect_mode=self.letterbox or rect_mode)

    def update_labels_info(self, label):
        if self.letterbox and not self.augment:
            label['bboxes'] = label['bboxes'].astype('float64')
        return super().update_labels_info(label)

    def build_transforms(self, hyp=None):
        """Temporary, only for evaluation."""
        if self.augment:
            hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
            hyp.mixup = hyp.mixup if self.augment and not self.rect else 0.0
            transforms = v8_transforms(self, self.imgsz, hyp, stretch=not self.letterbox)
        elif self.letterbox:
            transforms = Compose([LetterBox((self.imgsz, self.imgsz), auto=False, scaleFill=False)])
        else:
            transforms = Compose([])
        transforms.append(
            Format(bbox_format='xywh',
                   normalize=True,
                   return_mask=self.use_segments,
                   return_keypoint=self.use_keypoints,
                   batch_idx=True,
                   mask_ratio=hyp.mask_ratio,
                   mask_overlap=hyp.overlap_mask))
        return transforms


class RTDETRValidator(DetectionValidator):
    """
    RTDETRValidator extends the DetectionValidator class to provide validation capabilities specifically tailored for
    the RT-DETR (Real-Time DETR) object detection model.

    The class allows building of an RTDETR-specific dataset for validation, applies Non-maximum suppression for
    post-processing, and updates evaluation metrics accordingly.

    Example:
        ```python
        from ultralytics.models.rtdetr import RTDETRValidator

        args = dict(model='rtdetr-l.pt', data='coco8.yaml')
        validator = RTDETRValidator(args=args)
        validator()
        ```

    Note:
        For further details on the attributes and methods, refer to the parent DetectionValidator class.
    """

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        if LETTERBOX:
            batch['metric_boxes'] = batch['bboxes']
            batch['bboxes'] = batch['bboxes'].float()
        return batch

    def build_dataset(self, img_path, mode='val', batch=None):
        """
        Build an RTDETR Dataset.

        Args:
            img_path (str): Path to the folder containing images.
            mode (str): `train` mode or `val` mode, users are able to customize different augmentations for each mode.
            batch (int, optional): Size of batches, this is for `rect`. Defaults to None.
        """
        return RTDETRDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,  # no augmentation
            hyp=self.args,
            rect=False,  # no rect
            cache=self.args.cache or None,
            prefix=colorstr(f'{mode}: '),
            classes=self.args.classes,
            single_cls=self.args.single_cls,
            data=self.data)

    def postprocess(self, preds):
        """Select confident predictions without NMS, preserving the 8.0.201 output protocol."""
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        bs, _, nd = preds.shape
        bboxes, scores = preds.split((4, nd - 4), dim=-1)
        outputs = []
        for i, bbox in enumerate(bboxes):  # (300, 4)
            bbox = ops.xywh2xyxy(bbox) * self.args.imgsz
            score, cls = scores[i].max(-1)  # (300, )
            idx = score > self.args.conf
            if self.args.classes is not None:
                idx &= (cls[:, None] == cls.new_tensor(self.args.classes)).any(1)
            pred = torch.cat([bbox, score[..., None], cls[..., None]], dim=-1)[idx]
            # Sort by confidence to correctly get internal metrics
            pred = pred[pred[:, 4].argsort(descending=True)][:self.args.max_det]
            outputs.append(pred)

        return outputs

    def update_metrics(self, preds, batch):
        """Metrics."""
        for si, pred in enumerate(preds):
            idx = batch['batch_idx'] == si
            cls = batch['cls'][idx]
            bbox = batch.get('metric_boxes', batch['bboxes'])[idx]
            nl, npr = cls.shape[0], pred.shape[0]  # number of labels, predictions
            shape = batch['ori_shape'][si]
            correct_bboxes = torch.zeros(npr, self.niou, dtype=torch.bool, device=self.device)  # init
            self.seen += 1

            if npr == 0:
                if nl:
                    self.stats.append((correct_bboxes, *torch.zeros((2, 0), device=self.device), cls.squeeze(-1)))
                    if self.args.plots:
                        self.confusion_matrix.process_batch(detections=None, labels=cls.squeeze(-1))
                continue

            # Predictions
            if self.args.single_cls:
                pred[:, 5] = 0
            predn = pred.clone()
            if LETTERBOX:
                restore_boxes(predn[:, :4], batch, si)
            else:
                predn[..., [0, 2]] *= shape[1] / self.args.imgsz  # native-space pred
                predn[..., [1, 3]] *= shape[0] / self.args.imgsz  # native-space pred

            # Evaluate
            if nl:
                tbox = ops.xywh2xyxy(bbox)  # target boxes
                if LETTERBOX:
                    tbox = restore_boxes(tbox * self.args.imgsz, batch, si).float()
                else:
                    tbox[..., [0, 2]] *= shape[1]  # native-space pred
                    tbox[..., [1, 3]] *= shape[0]  # native-space pred
                labelsn = torch.cat((cls, tbox), 1)  # native-space labels
                # NOTE: To get correct metrics, the inputs of `_process_batch` should always be float32 type.
                correct_bboxes = self._process_batch(predn.float(), labelsn)
                # TODO: maybe remove these `self.` arguments as they already are member variable
                if self.args.plots:
                    self.confusion_matrix.process_batch(predn, labelsn)
            self.stats.append((correct_bboxes, pred[:, 4], pred[:, 5], cls.squeeze(-1)))  # (conf, pcls, tcls)

            # Save
            if self.args.save_json:
                self.pred_to_json(predn, batch['im_file'][si])
            if self.args.save_txt:
                file = self.save_dir / 'labels' / f'{Path(batch["im_file"][si]).stem}.txt'
                self.save_one_txt(predn, self.args.save_conf, shape, file)
