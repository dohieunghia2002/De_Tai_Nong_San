"""WeedMap (Sa et al., Remote Sensing 2018, 10(9):1423): the second dataset of the decision layer, run with the
protocol frozen on WeedsGalore (docs/BAN_GIAO_SESSION.md, item 9, agreed with the user on 02/12/2026).

Only the five RedEdge-M orthomosaics are used (000-004: Rheinbach, Germany, one flight on 18/09/2017, ground sampling
distance 0.94-1.07 cm): their five bands B, G, R, RE, NIR are those of WeedsGalore. The authors' split: training on
000, 001, 002, 004, test on 003. The data are Tiles.zip of the ETH Research Collection record (DOI
10.3929/ethz-c-000788571; rights "In Copyright - Non-Commercial Use Permitted"): tiles of 360 x 480 pixels cut row by
row from each orthomosaic (frame = row * columns + column, numbered from 0), the orthomosaic padded at the bottom and
right (the authors' scripts/redEdge_from_tile_to_ortho_ground_truth.m; grid and padding as in the README table).

This module prepares the data on a Colab CPU runtime: it downloads the archive (resumed, size and MD5 checked),
extracts the RedEdge tiles only, checks them against the dataset description and writes one file per orthomosaic:
  weedmap_<map>.npz  ids ('003_frame0042'), row and col (the tile's place in its orthomosaic grid), x (N, 5, 360, 480;
                     B, G, R, RE, NIR, as stored), y (N, 360, 480) uint8: 0 background, 1 crop, 2 weed, IGNORE where
                     the mask marks a pixel invalid or its label is none of these.
Only effective tiles are kept (at least one valid pixel; the README counts them per orthomosaic).
Masks: the README says white marks valid pixels, but the first run (02/12/2026) found the white side mostly black in
every band (no data) and the effective tiles far above the README's counts. The valid side is therefore taken from the
data for each orthomosaic (mask_polarity: the side rarely black in all bands, the other side mostly black); the
preparation stops if the two sides are not clearly apart, and the summary compares the effective tiles with the
README.
Labels: the index images (16 bit) store background 0, crop 1, weed 2 and 'non-class' 10000 (README), but the authors'
script notes that crop is sometimes stored as 10000 and turns it into 1. The index labels, which the authors trained
on, are kept, and checked against the colour images (black background, green crop, red weed): 10000 becomes crop only
if at least 99.9 % of the valid pixels holding it are green there, and is ignored otherwise; every disagreement between
the two is counted. prep_summary.json records every check, to be read before any training.
The layout inside the archive is not assumed beyond the README: macOS metadata (__MACOSX, ._ files) is skipped, each
orthomosaic's folder is found by its content (tile, mask and groundtruth folders, ground truth named <map>_frame...),
and zip files under Tiles/RedEdge (the former download page offered one per orthomosaic) are extracted only when an
orthomosaic is not found as a folder; one found twice must have the same files in both copies.

  python -m src.weeds.weedmap --zip /content/Tiles.zip --work /content/weedmap --out <folder for the npz files>
"""
import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

TILES_URL = ('https://www.research-collection.ethz.ch/server/api/core/bitstreams/'
             '3f3f5565-f89c-4dbf-b074-b695fc8121d5/content')
TILES_BYTES = 2294199316
TILES_MD5 = '080e6ef875c2ce8f0dcb179e64dd6889'
MAPS = ('000', '001', '002', '003', '004')
TRAIN_MAPS = ('000', '001', '002', '004')
TEST_MAPS = ('003',)
BANDS = ('B', 'G', 'R', 'RE', 'NIR')
TILE_H, TILE_W = 360, 480
# README table of the dataset and the authors' redEdge_from_tile_to_ortho_ground_truth.m
GRID = {'000': (17, 13), '001': (16, 11), '002': (18, 14), '003': (17, 12), '004': (13, 9)}  # tile rows, columns
PADDING = {'000': (266, 245), '001': (186, 413), '002': (75, 317), '003': (125, 290), '004': (174, 1)}
EFFECTIVE_TILES = {'000': 107, '001': 90, '002': 145, '003': 94, '004': 61}
GSD_CM = {'000': 1.04, '001': 0.94, '002': 0.96, '003': 0.99, '004': 1.07}
NON_CLASS = 10000
IGNORE = 255
# 2: the valid side of the masks is taken from the data (mask_polarity); version 1 (first run, 02/12/2026) took the
# README's white, which kept the black padding. The notebook redoes a preparation of another version.
PREP_VERSION = 2
COLOURS = {(0, 0, 0): 0, (0, 255, 0): 1, (255, 0, 0): 2}  # colour ground truth: background, crop, weed


# ------------------------------------------------------------------------------------------------------ download
def file_md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def check_download(path, size=TILES_BYTES, md5=TILES_MD5):
    """Raise unless the file has the published size and MD5."""
    path = Path(path)
    got_size = path.stat().st_size if path.exists() else None
    if got_size != size:
        raise ValueError(f'{path}: {"missing" if got_size is None else f"{got_size} bytes"}, expected {size} bytes')
    got = file_md5(path)
    if got != md5:
        raise ValueError(f'{path}: MD5 {got}, expected {md5}')


def fetch(dest, url=TILES_URL, size=TILES_BYTES, md5=TILES_MD5, runner=None):
    """Download url to dest with curl and check it. curl resumes a partial file (-C -), retries a busy server and,
    with --fail, never saves an error page as the file. A file larger than size, or one that fails the size or MD5
    check after curl, is deleted so that the next attempt starts again. runner(cmd) runs curl (tests replace it)."""
    import subprocess
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > size:
        dest.unlink()
    if not dest.exists() or dest.stat().st_size < size:
        cmd = ['curl', '-L', '--fail', '--retry', '5', '--retry-delay', '30', '-C', '-', '-o', str(dest), url]
        (runner or (lambda c: subprocess.run(c, check=True)))(cmd)
    try:
        check_download(dest, size, md5)
    except ValueError:
        dest.unlink(missing_ok=True)
        raise


# ----------------------------------------------------------------------------------------------------- extraction
def _skipped(parts):
    """macOS metadata in an archive: the __MACOSX tree and AppleDouble files (._name)."""
    return '__MACOSX' in parts or (bool(parts) and parts[-1].startswith('._'))


def _extract(zf, info, into):
    """Extract one member under into, refusing a path that would leave it."""
    target = (into / Path(*PurePosixPath(info.filename).parts)).resolve()
    if target != into and into not in target.parents:
        raise ValueError(f'unsafe path in the archive: {info.filename}')
    zf.extract(info, into)


def extract_rededge(zip_path, work):
    """Extract the members under Tiles/RedEdge/ (at any depth of the archive, macOS metadata skipped) into work;
    returns the RedEdge folder."""
    work = Path(work).resolve()
    roots = set()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            parts = PurePosixPath(info.filename).parts
            hits = [i for i in range(len(parts) - 1) if parts[i] == 'Tiles' and parts[i + 1] == 'RedEdge']
            if not hits or _skipped(parts):
                continue
            _extract(zf, info, work)
            roots.add(work.joinpath(*parts[:hits[0] + 2]))
    if len(roots) != 1:
        raise ValueError(f'expected one Tiles/RedEdge folder in {zip_path}, found {sorted(map(str, roots))}')
    return roots.pop()


def _discover(root):
    """Folders under root holding tile, mask and groundtruth folders, by orthomosaic (from the ground-truth names)."""
    found = {}
    for gt in sorted(p for p in Path(root).rglob('groundtruth') if p.is_dir()):
        d = gt.parent
        if not ((d / 'tile').is_dir() and (d / 'mask').is_dir()):
            continue
        prefixes = {p.name.split('_frame')[0] for p in gt.glob('*_frame*_GroundTruth_iMap.png')
                    if not p.name.startswith('._')}
        if len(prefixes) != 1:
            raise ValueError(f'{gt}: ground truth of several or no orthomosaics: {sorted(prefixes)}')
        found.setdefault(prefixes.pop(), []).append(d)
    return found


def _listing(d):
    return sorted(str(p.relative_to(d)) for p in d.rglob('*') if p.is_file())


def find_map_dirs(root, maps=MAPS):
    """The folder of each orthomosaic under root, found by its content (tile, mask and groundtruth folders, ground
    truth named <map>_frameYYYY_GroundTruth_iMap.png). Zip files under root (the former download page offered one per
    orthomosaic) are extracted, into <name>_unzipped next to them, only when an orthomosaic is not found as a folder.
    An orthomosaic found twice keeps the folder outside any _unzipped copy, and both copies must list the same files."""
    root = Path(root).resolve()
    found = _discover(root)
    if any(m not in found for m in maps):
        for inner in sorted(root.rglob('*.zip')):
            into = (inner.parent / (inner.stem + '_unzipped')).resolve()
            if into.exists():
                continue
            with zipfile.ZipFile(inner) as zf:
                for info in zf.infolist():
                    if not _skipped(PurePosixPath(info.filename).parts):
                        _extract(zf, info, into)
        found = _discover(root)
    dirs = {}
    for m in maps:
        cands = found.get(m, [])
        if not cands:
            raise ValueError(f'orthomosaic {m} not found under {root}; found {sorted(found)}')
        cands = sorted(cands, key=lambda d: (any(q.name.endswith('_unzipped') for q in [d, *d.parents]), str(d)))
        for other in cands[1:]:
            if _listing(other) != _listing(cands[0]):
                raise ValueError(f'orthomosaic {m} found twice with different files: {cands[0]} and {other}')
        dirs[m] = cands[0]
    return dirs


# -------------------------------------------------------------------------------------------------------- reading
def read_png(path, rgb=False):
    """Pixel array and PIL mode of a PNG. rgb: converted to RGB (a palette or alpha channel resolved), for the colour
    ground truth; otherwise as stored, a palette image being refused (its values would be palette indices)."""
    from PIL import Image
    with Image.open(path) as im:
        mode = im.mode
        if rgb:
            return np.array(im.convert('RGB')), mode
        if mode in ('P', 'PA'):
            raise ValueError(f'{path}: palette image ({mode}) where pixel values are expected')
        return np.array(im), mode


def single_channel(a, what):
    """A band or mask image as (H, W): a grey image as is, an RGB(A) image only if its colour channels are equal."""
    if a.ndim == 2:
        return a
    if a.ndim == 3 and a.shape[2] >= 3 and all(np.array_equal(a[..., 0], a[..., k]) for k in (1, 2)):
        return a[..., 0]
    raise ValueError(f'{what}: expected one channel, got shape {a.shape}')


def colour_class(colour):
    """Class of each pixel of a colour ground truth (0 background, 1 crop, 2 weed), -1 for any other colour."""
    rgb = colour[..., :3].astype(np.int32)
    out = np.full(rgb.shape[:2], -1, dtype=np.int8)
    for c, k in COLOURS.items():
        out[(rgb[..., 0] == c[0]) & (rgb[..., 1] == c[1]) & (rgb[..., 2] == c[2])] = k
    return out


def tile_files(map_dir, m, frame):
    name = f'frame{frame:04d}.png'
    gt = map_dir / 'groundtruth'
    return {'bands': [map_dir / 'tile' / b / name for b in BANDS], 'mask': map_dir / 'mask' / name,
            'imap': gt / f'{m}_frame{frame:04d}_GroundTruth_iMap.png',
            'colour': gt / f'{m}_frame{frame:04d}_GroundTruth_color.png'}


def _shaped(a, shape, what):
    if a.shape != shape:
        raise ValueError(f'{what}: shape {a.shape}, expected {shape}')
    return a


def read_map(map_dir, m, grid=None, shape=(TILE_H, TILE_W)):
    """Every effective tile of one orthomosaic (frames in grid order), with the cross-table of index and colour labels
    over valid pixels, the count of tiles whose image is not all black, the PIL modes met and the mask check. Masks and
    bands are read for every frame first, to find the valid side of the masks (mask_polarity); labels are read only
    for tiles with a valid pixel."""
    rows, cols = (grid or GRID)[m]
    map_dir = Path(map_dir)
    tiles, cross, modes = [], Counter(), {k: set() for k in ('band', 'mask', 'imap', 'colour')}
    image_effective = frames_without_bands = 0
    frames, counts = [], Counter()
    tiles_with = {'white': 0, 'black': 0}
    for frame in range(rows * cols):  # pass 1: masks and bands of every frame
        f = tile_files(map_dir, m, frame)
        a, mode = read_png(f['mask'])
        modes['mask'].add(mode)
        white = _shaped(single_channel(a, f['mask']), shape, f['mask']) > 0
        tiles_with['white'] += bool(white.any())
        tiles_with['black'] += bool((~white).any())
        x = None
        if all(p.exists() for p in f['bands']):
            bands = []
            for p in f['bands']:
                a, mode = read_png(p)
                modes['band'].add(f'{mode} {a.dtype}')
                bands.append(_shaped(single_channel(a, p), shape, p))
            x = np.stack(bands)
            black = (x == 0).all(axis=0)  # no data: 0 in every band
            image_effective += bool((~black).any())
            for side, region in (('white', white), ('black', ~white)):
                counts[f'{side}_black'] += int((region & black).sum())
                counts[f'{side}_content'] += int((region & ~black).sum())
        else:
            frames_without_bands += 1
        frames.append((frame, f, white, x))
    valid_value, black_shares = mask_polarity(counts)
    for frame, f, white, x in frames:  # pass 2: labels of the tiles with a valid pixel
        valid = white if valid_value == 'white' else ~white
        if not valid.any():
            continue
        if x is None:
            raise FileNotFoundError(f'{m} frame {frame}: band images missing for a tile with valid pixels')
        imap, mode = read_png(f['imap'])
        modes['imap'].add(mode)
        colour, mode = read_png(f['colour'], rgb=True)
        modes['colour'].add(mode)
        imap = _shaped(imap, shape, f['imap']).astype(np.int32)
        colour = _shaped(colour_class(colour), shape, f['colour'])
        v, c = np.unique(np.stack([imap[valid], colour[valid]]), axis=1, return_counts=True)
        cross.update({(int(a), int(b)): int(n) for (a, b), n in zip(v.T, c)})
        tiles.append({'frame': frame, 'row': frame // cols, 'col': frame % cols, 'x': x, 'imap': imap,
                      'valid': valid})
    return {'tiles': tiles, 'cross': cross, 'image_effective': image_effective,
            'frames_without_bands': frames_without_bands, 'modes': {k: sorted(v) for k, v in modes.items()},
            'mask': {'valid_value': valid_value, 'black_share': black_shares, 'tiles_with': tiles_with,
                     'pixels': dict(counts)}}


def mask_polarity(counts, max_black_valid=0.05, min_black_invalid=0.5):
    """Which mask value marks the valid pixels, taken from the data: the side ('white': mask > 0, or 'black') whose
    pixels are rarely black in all five bands, while the other side mostly is. The README says white is valid, but the
    first run (02/12/2026) kept mostly black pixels that way. counts: <side>_black and <side>_content pixel counts.
    Returns (side, black share of each side); raises when the two sides are not that clearly apart."""
    share = {}
    for side in ('white', 'black'):
        n = counts.get(f'{side}_black', 0) + counts.get(f'{side}_content', 0)
        share[side] = counts.get(f'{side}_black', 0) / n if n else None
    for valid, other in (('white', 'black'), ('black', 'white')):
        if share[valid] is not None and share[valid] <= max_black_valid and (
                share[other] is None or share[other] >= min_black_invalid):
            return valid, share
    raise ValueError(f'the mask does not separate image content from black pixels: black share {share}')


def to_labels(imap, valid, crop_10000):
    """0 background, 1 crop, 2 weed, IGNORE for invalid pixels and any other label (10000 as crop if crop_10000)."""
    y = np.full(imap.shape, IGNORE, dtype=np.uint8)
    for k in (0, 1, 2):
        y[valid & (imap == k)] = k
    if crop_10000:
        y[valid & (imap == NON_CLASS)] = 1
    return y


def label_rule(cross, min_green=0.999):
    """Whether label 10000 is crop: at least min_green of the valid pixels holding it are green in the colour image.
    Also the share of valid 0/1/2 labels that the colour image gives another class (reported, not acted on)."""
    non = {c: n for (a, c), n in cross.items() if a == NON_CLASS}
    total_non = sum(non.values())
    green = non.get(1, 0) / total_non if total_non else None
    labelled = sum(n for (a, _), n in cross.items() if a in (0, 1, 2))
    disagree = sum(n for (a, c), n in cross.items() if a in (0, 1, 2) and c != a)
    return {'crop_10000': bool(total_non) and green >= min_green, 'pixels_10000': total_non,
            'green_share_of_10000': green, 'labelled_pixels': labelled, 'disagreeing_pixels': disagree,
            'disagreeing_share': disagree / labelled if labelled else None,
            'unknown_labels': sorted({a for (a, _) in cross if a not in (0, 1, 2, NON_CLASS)})}


def prepare(root, out, maps=MAPS, grid=None, shape=(TILE_H, TILE_W), expected=None):
    """Read, check and pack every orthomosaic; returns the summary (also written to out/prep_summary.json)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    expected = EFFECTIVE_TILES if expected is None else expected
    dirs = find_map_dirs(root, maps)
    read = {m: read_map(dirs[m], m, grid, shape) for m in maps}
    for m, r in read.items():
        if not r['tiles']:
            raise ValueError(f'orthomosaic {m}: no tile with a valid pixel in {dirs[m]}')
    cross_all = Counter()
    for r in read.values():
        cross_all.update(r['cross'])
    rule = label_rule(cross_all)
    crop_10000 = rule['crop_10000']
    summary = {'prep_version': PREP_VERSION, 'source': {'url': TILES_URL, 'bytes': TILES_BYTES, 'md5': TILES_MD5},
               'bands': list(BANDS), 'labels': rule, 'maps': {}}
    for m, r in read.items():
        tiles = r['tiles']
        x = np.stack([t['x'] for t in tiles])
        y = np.stack([to_labels(t['imap'], t['valid'], crop_10000) for t in tiles])
        ids = np.array([f'{m}_frame{t["frame"]:04d}' for t in tiles])
        np.savez_compressed(out / f'weedmap_{m}.npz', ids=ids, row=np.array([t['row'] for t in tiles]),
                            col=np.array([t['col'] for t in tiles]), x=x, y=y)
        counts = {name: int((y == k).sum()) for k, name in ((0, 'background'), (1, 'crop'), (2, 'weed'),
                                                            (IGNORE, 'ignored'))}
        labelled = counts['background'] + counts['crop'] + counts['weed']
        summary['maps'][m] = {
            'role': 'test' if m in TEST_MAPS else 'train', 'folder': str(dirs[m]), 'grid': list((grid or GRID)[m]),
            'effective_tiles': len(tiles), 'effective_tiles_readme': expected.get(m),
            'tiles_with_nonblack_image': r['image_effective'], 'frames_without_bands': r['frames_without_bands'],
            'mask': r['mask'], 'png_modes': r['modes'], 'x_shape': list(x.shape), 'x_dtype': str(x.dtype),
            'band_max': {b: int(x[:, i].max()) for i, b in enumerate(BANDS)},
            'pixels': counts, 'shares_of_labelled': {k: counts[k] / labelled for k in ('background', 'crop', 'weed')},
            'index_vs_colour': {f'{a}->{b}': n for (a, b), n in sorted(r['cross'].items())}}
        print(f'{m}: valid mask side {r["mask"]["valid_value"]} (black shares {r["mask"]["black_share"]}), '
              f'{len(tiles)} effective tiles (README {expected.get(m)}), x {x.shape} {x.dtype}, '
              f'crop share {counts["crop"] / labelled:.4f}, weed share {counts["weed"] / labelled:.4f}, '
              f'ignored {counts["ignored"]}, modes {r["modes"]}')
    (out / 'prep_summary.json').write_bytes((json.dumps(summary, indent=1) + '\n').encode('utf-8'))
    print('labels:', {k: rule[k] for k in ('crop_10000', 'pixels_10000', 'green_share_of_10000', 'disagreeing_share')},
          '| summary:', out / 'prep_summary.json')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--zip', required=True, help='Tiles.zip of the ETH Research Collection record')
    ap.add_argument('--work', required=True, help='folder on the Colab disk to extract the RedEdge tiles into')
    ap.add_argument('--out', required=True, help='folder for weedmap_<map>.npz and prep_summary.json (Drive)')
    a = ap.parse_args()
    check_download(a.zip)
    root = extract_rededge(a.zip, a.work)
    print('RedEdge tiles:', root, '| orthomosaic folders:', {m: str(d) for m, d in find_map_dirs(root).items()})
    prepare(root, a.out)


if __name__ == '__main__':
    main()
