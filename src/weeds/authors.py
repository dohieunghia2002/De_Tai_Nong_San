"""Evaluate the DeepLabv3+ checkpoints released by the WeedsGalore authors (ckpts.zip on the dataset DOI page) with
the evaluation code of this project (src.weeds.train.evaluate, the function that scored our own runs). Two uses:
check our evaluation against the paper (Celikkan et al. 2025, Tables 3 and 4), and run the decision layer on the
authors' own model next to ours.

Their network is VainF's DeepLabV3Plus with the first convolution replaced to take `in_channels` bands (their
src/nets/deeplabv3plus and src/evaluate.py); src.weeds.model has the same layers under other names, so the state dict
is renamed, never converted, and loaded with strict=True. Inputs are scaled to [0, 1] and RGB uses the first three
bands (R, G, B), as in their dataset class. Each checkpoint is evaluated twice:
  float32  as in the authors' evaluate.py: the numbers to compare with the paper;
  float16  autocast, as our runs were evaluated: shows what float16 inference alone changes, and gives the
           probabilities for the decision layer, so it treats both models alike.
Run on Colab GPU (on CPU both modes are float32):

  python -m src.weeds.authors --data <dir with weedsgalore_<split>.npz> --ckpts <dir with dlv3p_*.pth> --out <dir>

For each checkpoint <out>/<name>/ gets segmentation_metrics.json ('val' and 'test' from float16 inference, 'fp32' with
both splits in float32); 3-class checkpoints also get probs_val.npz and probs_test.npz in the format of
src.weeds.train, so `python -m src.weeds.analyze --out <out>/<name>` works on them.

With --mc, the two 3-class probabilistic checkpoints (dlv3p_do_*) are run instead, with MC dropout as in the authors'
evaluate_vimc.py and paper (Section 4.2, Table 6): dropout p = 0.5 after ResNet layer1-3 (src.weeds.model), every
dropout layer active at test time and the rest in eval mode, K = 5 passes in float32, batch 1, softmax averaged over
the passes, predictive entropy of the mean as the uncertainty. <out>/<name>/ gets segmentation_metrics.json,
probs_val.npz / probs_test.npz (the MC mean, same format) and mc_uncertainty_test.npz (predictive entropy and mutual
information per pixel, float16). The passes are random: torch is seeded once per split (seed 0).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from torch import nn

from src.weeds.analyze import clean
from src.weeds.data import BANDS, CLASSES3, PAPER_TEST_3CLASS_MSI, load_npz, to_3class
from src.weeds.model import DeepLabV3Plus
from src.weeds.train import confusion, evaluate, iou_from_confusion

CKPT_URL = 'https://doidata.gfz.de/weedsgalore_e_celikkan_2024/ckpts.zip'
CKPT_ZIP_BYTES = 886908486  # size served by GFZ on 2026-11-05
# deterministic checkpoints in ckpts.zip: name -> (input bands, classes)
CKPTS = {'dlv3p_msi_3': (5, 3), 'dlv3p_rgb_3': (3, 3), 'dlv3p_msi_6': (5, 6), 'dlv3p_rgb_6': (3, 6)}
# probabilistic (MC dropout) 3-class checkpoints in ckpts.zip, run with --mc
MC_CKPTS = {'dlv3p_do_msi_3': (5, 3), 'dlv3p_do_rgb_3': (3, 3)}
MC_DROPOUT = 0.5  # p_d in training and inference (paper, Section 4.2; nets/deeplabv3plus_do/backbones/resnet.py)
MC_SAMPLES = 5    # K forward passes (paper, Section 4.2; evaluate_vimc.py --mc_samples default)
MC_SEED = 0
# Celikkan et al. 2025, Table 6 (Prob. DLv3+, 3 classes, test), in %; the table gives no background IoU
PAPER_MC = {'dlv3p_do_msi_3': {'miou': 82.94, 'crop': 73.90, 'weed': 76.51, 'ece': 0.0018},
            'dlv3p_do_rgb_3': {'miou': 79.81, 'crop': 69.29, 'weed': 72.19, 'ece': 0.0041}}
# Celikkan et al. 2025, DeepLabv3+, test IoU in %: Table 3 (3 classes) and Table 4 (6 classes)
PAPER = {
    'dlv3p_msi_3': PAPER_TEST_3CLASS_MSI,
    'dlv3p_rgb_3': {'miou': 79.33, 'background': 97.97, 'crop': 67.93, 'weed': 72.08},
    'dlv3p_msi_6': {'miou': 55.52, 'background': 98.37, 'maize': 73.03, 'amaranth': 76.17, 'barnyard_grass': 53.55,
                    'quickweed': 21.11, 'weed_other': 10.86},
    'dlv3p_rgb_6': {'miou': 50.81, 'background': 97.94, 'maize': 71.46, 'amaranth': 74.32, 'barnyard_grass': 45.95,
                    'quickweed': 6.26, 'weed_other': 8.92},
}
# their parameter-name prefixes -> ours (src.weeds.model)
RENAMES = [('backbone.conv1.', 'stem.0.'), ('backbone.bn1.', 'stem.1.'), ('backbone.layer', 'layer'),
           ('classifier.project.', 'low_proj.'), ('classifier.aspp.convs.', 'aspp.branches.'),
           ('classifier.aspp.project.', 'aspp.project.'), ('classifier.classifier.', 'classifier.')]


def rename_state_dict(sd):
    out = {}
    for k, v in sd.items():
        name = k[len('module.'):] if k.startswith('module.') else k
        for old, new in RENAMES:
            if name.startswith(old):
                out[new + name[len(old):]] = v
                break
        else:
            raise KeyError(f'unexpected parameter name in checkpoint: {k}')
    return out


def load_checkpoint(path, bands, classes, dev, backbone_dropout=0.0):
    # weights_only: a third-party file must not be able to run code when unpickled
    sd = torch.load(path, map_location='cpu', weights_only=True)
    model = DeepLabV3Plus(bands, classes, pretrained_backbone=False, backbone_dropout=backbone_dropout)
    model.load_state_dict(rename_state_dict(sd), strict=True)
    return model.to(dev).eval()


def enable_mc_dropout(model):
    """Eval mode (batch norm uses its running statistics) with every dropout layer active, as evaluate_vimc.py."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    return model


@torch.no_grad()
def mc_evaluate(model, d, dev, samples=MC_SAMPLES, bands=None, seed=MC_SEED):
    """MC dropout over the tiles of split d, one tile at a time in float32. Returns the IoU of the mean prediction
    (as evaluate) and, per tile, P(crop), P(weed) of the mean, its predictive entropy and the mutual information
    (predictive entropy minus the mean entropy of the passes), in float16."""
    enable_mc_dropout(model)
    torch.manual_seed(seed)
    y = to_3class(d['y'])
    cm = torch.zeros(3, 3, dtype=torch.long, device=dev)
    probs, ent, mi = [], [], []
    for i in range(len(d['x'])):
        x = torch.from_numpy(d['x'][i:i + 1, :bands].astype(np.float32) / 65535.0).to(dev)
        p = torch.cat([torch.softmax(model(x).float(), dim=1) for _ in range(samples)])  # K x 3 x H x W
        m = p.mean(0)
        h = -(m * torch.log(m.clamp_min(1e-12))).sum(0)
        h_passes = -(p * torch.log(p.clamp_min(1e-12))).sum(1).mean(0)
        cm += confusion(m.argmax(0), torch.from_numpy(y[i].astype(np.int64)).to(dev), 3)
        probs.append(m[1:].half().cpu().numpy())
        ent.append(h.half().cpu().numpy())
        mi.append((h - h_passes).clamp_min(0).half().cpu().numpy())
    res = iou_from_confusion(cm.cpu(), CLASSES3)
    res['confusion'] = cm.cpu().tolist()
    return res, np.stack(probs), np.stack(ent), np.stack(mi)


def run_mc(data_dir, ckpt_dir, out_dir, dev, samples=MC_SAMPLES):
    missing = [n for n in MC_CKPTS if not (Path(ckpt_dir) / f'{n}.pth').exists()]
    if missing:
        raise FileNotFoundError(f'checkpoints not found in {ckpt_dir}: {missing}')
    splits = {s: load_npz(Path(data_dir) / f'weedsgalore_{s}.npz') for s in ('val', 'test')}
    summary = {}
    for name, (bands, classes) in MC_CKPTS.items():
        model = load_checkpoint(Path(ckpt_dir) / f'{name}.pth', bands, classes, dev, backbone_dropout=MC_DROPOUT)
        out = Path(out_dir) / name
        out.mkdir(parents=True, exist_ok=True)
        report = {'mc_samples': samples, 'backbone_dropout': MC_DROPOUT, 'seed': MC_SEED, 'precision': 'float32'}
        for split, d in splits.items():
            res, probs, ent, mi = mc_evaluate(model, d, dev, samples, bands)
            np.savez_compressed(out / f'probs_{split}.npz', ids=d['ids'], p_crop=probs[:, 0], p_weed=probs[:, 1])
            if split == 'test':
                np.savez_compressed(out / 'mc_uncertainty_test.npz', ids=d['ids'], entropy=ent, mutual_info=mi)
            report[split] = res
        paper = PAPER_MC[name]
        report['paper_test'] = paper
        report['test_minus_paper_miou'] = report['test']['miou'] - paper['miou']
        (out / 'segmentation_metrics.json').write_bytes(json.dumps(clean(report), indent=1).encode())
        t = report['test']
        summary[name] = {'bands': bands, 'paper': paper, 'test': per_class(t),
                         'test_minus_paper_miou': report['test_minus_paper_miou']}
        print(f'{name} (MC dropout, K={samples}): test mIoU {t["miou"]:.2f}, paper {paper["miou"]:.2f} '
              f'({report["test_minus_paper_miou"]:+.2f}) | crop {t["crop"]:.2f} / {paper["crop"]:.2f}, '
              f'weed {t["weed"]:.2f} / {paper["weed"]:.2f}')
        del model
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / 'mcdropout_vs_paper.json').write_bytes(json.dumps(clean(summary), indent=1).encode())
    return summary


def per_class(res):
    return {k: v for k, v in res.items() if k != 'confusion'}


def run(data_dir, ckpt_dir, out_dir, dev):
    if BANDS[:3] != ('R', 'G', 'B'):
        raise ValueError('RGB checkpoints expect the first three bands to be R, G, B')
    missing = [n for n in CKPTS if not (Path(ckpt_dir) / f'{n}.pth').exists()]
    if missing:
        raise FileNotFoundError(f'checkpoints not found in {ckpt_dir}: {missing}')
    splits = {s: load_npz(Path(data_dir) / f'weedsgalore_{s}.npz') for s in ('val', 'test')}
    summary = {}
    for name, (bands, classes) in CKPTS.items():
        model = load_checkpoint(Path(ckpt_dir) / f'{name}.pth', bands, classes, dev)
        out = Path(out_dir) / name
        out.mkdir(parents=True, exist_ok=True)
        report = {'fp32': {}}
        for split, d in splits.items():
            report['fp32'][split] = evaluate(model, d, dev, classes=classes, bands=bands, amp=False)
            if classes == 3:
                res, probs = evaluate(model, d, dev, keep_probs=True, classes=3, bands=bands, amp=True)
                np.savez_compressed(out / f'probs_{split}.npz', ids=d['ids'], p_crop=probs[:, 0], p_weed=probs[:, 1])
            else:
                res = evaluate(model, d, dev, classes=classes, bands=bands, amp=True)
            report[split] = res
        paper = PAPER[name]
        report['paper_test'] = paper
        report['fp32_test_minus_paper_miou'] = report['fp32']['test']['miou'] - paper['miou']
        report['test_minus_paper_miou'] = report['test']['miou'] - paper['miou']
        (out / 'segmentation_metrics.json').write_text(json.dumps(clean(report), indent=1))
        summary[name] = {'bands': bands, 'classes': classes, 'paper': paper,
                         'fp32_test': per_class(report['fp32']['test']), 'fp16_test': per_class(report['test']),
                         'fp32_test_minus_paper_miou': report['fp32_test_minus_paper_miou'],
                         'fp16_test_minus_paper_miou': report['test_minus_paper_miou']}
        t32, t16 = report['fp32']['test'], report['test']
        print(f'{name}: test mIoU float32 {t32["miou"]:.2f}, float16 {t16["miou"]:.2f}, paper {paper["miou"]:.2f} '
              f'(float32 - paper {report["fp32_test_minus_paper_miou"]:+.2f}) | float32 / paper: ' +
              ', '.join(f'{c} {t32[c]:.2f} / {v:.2f}' for c, v in paper.items() if c != 'miou'))
        del model
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / 'authors_vs_paper.json').write_text(json.dumps(clean(summary), indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mc', action='store_true', help='run the MC dropout checkpoints (dlv3p_do_*) instead')
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '')
    (run_mc if args.mc else run)(args.data, args.ckpts, args.out, dev)


if __name__ == '__main__':
    main()
