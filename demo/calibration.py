"""The technician's update of the system: another segmentation model, or new thresholds, for example for a new field.
A model is run on labelled tiles; its share of weed pixels in every cell and the labels give the two conformal
thresholds (src.weeds.decision) and its mIoU. No Streamlit here, so tests can import it.

Labelled tiles are uploaded as the images of a flight plus one label image per tile, '<tile>.png' as in WeedsGalore:
8-bit, one class number per pixel (0 soil, 1 crop, 2-5 weed). The test tiles of WeedsGalore serve as well: the
thresholds are then calibrated on the 216 cells of the flights before spraying, as the project's own.
"""
import hashlib
import io
import re

import numpy as np
import pandas as pd
from PIL import Image

import core as C
import flight as FL
import pipeline as PL

ANY_PNG = re.compile(r'.*\.png$', re.IGNORECASE)
WEED_CLASSES = len(C.SEMANTIC_CLASSES) - 2  # after soil and crop


# ---------------------------------------------------------------- models

def weight_files():
    return sorted(PL.CKPT_DIR.glob('*.pth')) + sorted(PL.CKPT_DIR.glob('*.pt'))


def version(path):
    """The first 8 characters of the file's SHA-256: another file under the same name is another version."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()[:8]


# ---------------------------------------------------------------- labelled tiles

def read_labelled(files):
    """Uploaded band images with their labels, loose or in zips. files: (name, bytes) pairs. Returns {tile: (its five band
    files, label (600, 600) uint8)}. Every problem is named in one ValueError, one per line, as flight.read_flight."""
    images = PL.unpack_zips(files, wanted=ANY_PNG)
    bands = [f for f in images if PL.BAND_FILE.match(f[0])]
    labels = {name[:-len('.png')]: data for name, data in images if not PL.BAND_FILE.match(name)}
    groups, _ = FL.read_flight(bands)
    out, problems = {}, []
    for tile, members in groups.items():
        try:
            if tile not in labels:
                raise ValueError(f'thiếu ảnh nhãn `{tile}.png`.')
            try:
                y = np.array(Image.open(io.BytesIO(labels[tile])))
            except (OSError, SyntaxError, Image.DecompressionBombError):
                raise ValueError(f'không đọc được ảnh nhãn `{tile}.png`.') from None
            if y.dtype != np.uint8 or y.shape != (C.TILE, C.TILE) or y.max() > 1 + WEED_CLASSES:
                raise ValueError(f'ảnh nhãn `{tile}.png` phải là ảnh 8 bit một kênh, {C.TILE} × {C.TILE} điểm ảnh, mỗi điểm '
                                 f'ảnh là số của lớp: 0 đất, 1 cây trồng, 2–{1 + WEED_CLASSES} cỏ.')
            out[tile] = members, y
        except ValueError as e:
            problems.append(f'Ô ảnh {tile}: {e}')
    if problems:
        raise ValueError('\n'.join(problems))
    return out


# ---------------------------------------------------------------- calibration

def score_tiles(model, tiles):
    """Run the model over labelled tiles: an iterable of (tile, uint16 bands, label). Returns one row per cell (tile, date,
    labelled weed share w, score s) and the mIoU (%) over all their pixels, classes soil, crop and weed."""
    import torch
    from src.weeds.train import confusion, iou_from_confusion
    cells, cm = [], torch.zeros(3, 3, dtype=torch.long)
    for tile, x, y in tiles:
        p, y3 = PL.segment(model, x)[0], C.to_3class(y)
        cells.append(C.cell_table([tile], y3[None], p[1][None], p[2][None], PL.CELL))
        cm += confusion(torch.from_numpy(p.argmax(0).astype(np.int64)), torch.from_numpy(y3.astype(np.int64)))
    return pd.concat(cells, ignore_index=True), iou_from_confusion(cm)['miou']


def calibrate(cells, tau, alpha, beta, calibration):
    """The two thresholds from labelled cells, in the form of store.add_thresholds. calibration: which data these are."""
    need, s = C.needs_spray(cells['w'], tau), cells['s'].to_numpy()
    return {'tau': tau, 'alpha': alpha, 'beta': beta, 'calibration': calibration,
            'lam_lo': PL.lower_threshold(s[need], alpha), 'lam_hi': PL.upper_threshold(s[~need], beta),
            'n_need': int(need.sum()), 'n_no_need': int((~need).sum())}


def cells_needed(level):
    """The fewest cells of a class whose threshold is finite at this error level (9 at 10 %, 19 at 5 %)."""
    return next(n for n in range(1, 10000) if np.isfinite(PL.lower_threshold(np.zeros(n), level)))


def warnings(t):
    """What the thresholds t cannot do, one sentence each."""
    spray, no_spray = C.DECISION_VI[C.SPRAY], C.DECISION_VI[C.NO_SPRAY]
    out = []
    if not np.isfinite(t['lam_lo']):
        out.append(f'Chỉ có {t["n_need"]} ô cần phun, mức bỏ sót {FL.F.pct(t["alpha"], 0)} cần ít nhất '
                   f'{cells_needed(t["alpha"])} ô: hệ thống sẽ không quyết định {no_spray} được ô nào.')
    elif t['lam_lo'] <= 0:
        out.append(f'Mô hình không thấy cỏ ở quá nhiều ô cần phun (λ1 = 0): hệ thống sẽ không quyết định {no_spray} được '
                   'ô nào.')
    if not np.isfinite(t['lam_hi']):
        out.append(f'Chỉ có {t["n_no_need"]} ô không cần phun, mức phun nhầm {FL.F.pct(t["beta"], 0)} cần ít nhất '
                   f'{cells_needed(t["beta"])} ô: hệ thống sẽ không quyết định {spray} được ô nào.')
    return out
