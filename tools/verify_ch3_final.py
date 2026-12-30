"""CPU gates for the five Chapter 3 final runs. Run with python -m tools.verify_ch3_final."""
import torch
from tools.verify_chapter3 import (ROOT, VARIANT_REGISTRY, RTDETRDetectionModel,
                                   check_6_fuse_and_onnx, load_remapped_r18_weights)
from train_ch3 import Ch3RTDETRTrainer
from ultralytics.models.utils.loss import scale_aware_indices

ORDER = ('iasffm_no_hf', 'iasffm_no_lf', 'iasffm_o2m_v3', 'iasffm_std', 'iasffm_no_res')


def main():
    torch.set_num_threads(2)
    boxes = torch.tensor([[.2, .3, .01, .02], [.5, .5, .04, .04], [.1, .1, .1, .1]])
    assert scale_aware_indices(boxes, 6).tolist() == [0, 1, 2, 1, 2]
    assert scale_aware_indices(boxes, 4).tolist() == [0, 1, 2, 1]
    assert not scale_aware_indices(boxes[:0], 3).numel()
    for v in ('iasffm', *ORDER):
        torch.manual_seed(0)
        m = RTDETRDetectionModel(str(VARIANT_REGISTRY[v].yaml_path), nc=3, verbose=False)
        m.nc = 3
        t = object.__new__(Ch3RTDETRTrainer)
        t.ch3_variant, t.ch3_training_overrides = v, {}
        t._apply_ch3_training_config(m)
        r = load_remapped_r18_weights(m, ROOT / 'weights/rtdetr-r18.pt', v, strict_verify=True, verbose=False)
        assert (r['transferred_count'], r['source_items'], r['strict_verified']) == (524, 533, True)
        a = m.model[20]
        assert a.ablation == ('full' if v in ('iasffm', 'iasffm_o2m_v3') else v[7:])
        x = torch.randn(1, 256, 21, 21)
        assert (x - a(x)).abs().max() < 1e-5
        if v == 'iasffm':
            y = a(x)
            del a.ablation
            assert torch.equal(a(x), y)
            continue
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        for step in range(2):
            batch = dict(img=torch.rand(2, 3, 320, 320), cls=torch.tensor([[0.], [2.], [1.]]),
                         bboxes=boxes, batch_idx=torch.tensor([0., 0., 0.]))
            opt.zero_grad()
            loss, _ = m.loss(batch)
            assert loss.isfinite()
            loss.backward()
            assert all(p.grad.isfinite().all() for p in m.parameters() if p.grad is not None)
            opt.step()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in a.parameters())
        assert m.criterion.o2m_scale_aware == (v == 'iasffm_o2m_v3')
        if m.criterion.o2m_scale_aware:
            assert any(p.grad is not None and p.grad.abs().sum() for p in m.model[-1].o2m.parameters())
            t.model, t.epochs, t.epoch = m, 150, 30
            Ch3RTDETRTrainer._update_o2m_anneal_weight(t)
            assert not m.model[-1].o2m_active
            assert m.criterion.o2m_loss_weight == 0
        print(v, '524/533, two backward steps PASS')
        check_6_fuse_and_onnx({v: m.eval()}, True)
    print('FINAL FIVE PASS')


if __name__ == '__main__':
    main()
