"""Real-weight static export and ORT checks at the four approved input settings."""
from pathlib import Path
import torch
from train_ch3 import Ch3RTDETRTrainer
from tools.verify_chapter3 import (VARIANT_REGISTRY, RTDETRDetectionModel,
                                   load_remapped_r18_weights, check_6_fuse_and_onnx)
from experiments_ch3.topic_rows import SYNERGY

if __name__ == '__main__':
    for label in SYNERGY:
        torch.manual_seed(0)
        variant, size = ('iasffm', 800) if label == 'iasffm_img800' else (label, 640)
        model = RTDETRDetectionModel(str(VARIANT_REGISTRY[variant].yaml_path), nc=3, verbose=False)
        trainer = object.__new__(Ch3RTDETRTrainer)
        trainer.ch3_variant = variant
        trainer.ch3_training_overrides = {}
        trainer._apply_ch3_training_config(model)
        load_remapped_r18_weights(model, Path('weights/rtdetr-r18.pt'), variant,
                                  strict_verify=True, verbose=False)
        check_6_fuse_and_onnx({variant: model}, True, size)
    print('FOUR SCREEN CHECKS PASSED')
