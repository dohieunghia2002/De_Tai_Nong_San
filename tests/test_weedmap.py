"""WeedMap preparation (src.weeds.weedmap) on small archives written here with the layout of the real one, and with the
variants it may have (macOS metadata, one zip per orthomosaic, a folder and its zip both present, palette colour
images, no ground truth for empty tiles, masks white where the data are missing): only the RedEdge tiles are
extracted, tiles keep their place in the orthomosaic grid, invalid pixels are ignored, the valid side of the masks
comes from the data and the label 10000 follows the colour ground truth. The download helper is checked with a fake
curl."""
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from src.weeds.weedmap import (BANDS, GRID, IGNORE, NON_CLASS, PREP_VERSION, check_download, colour_class,
                               extract_rededge, fetch, find_map_dirs, label_rule, mask_polarity, prepare, read_png)

SHAPE = (4, 6)  # tile height, width of the small archives
GRIDS = {'003': (2, 2)}
GREEN, RED, BLACK = (0, 255, 0), (255, 0, 0), (0, 0, 0)


def png_bytes(a, palette=False):
    buf = io.BytesIO()
    im = Image.fromarray(a)
    if palette:
        im = im.convert('P', palette=Image.ADAPTIVE, colors=8)
    im.save(buf, format='PNG')
    return buf.getvalue()


def tile_arrays(frame, valid_tile=True, non_class_colour=GREEN, white_valid=True):
    """Bands, mask, index labels and colour labels of one small tile. Row 0: background, row 1: crop, row 2: weed,
    row 3: label 10000 painted non_class_colour; the last column is invalid, black in every band as missing data are;
    an invalid tile is all black. The mask is white where valid (the README), or where invalid if not white_valid."""
    h, w = SHAPE
    bands = [np.full(SHAPE, 10 * (i + 1) + frame, dtype=np.uint8) for i in range(len(BANDS))]
    valid = np.ones(SHAPE, dtype=bool)
    valid[:, -1] = False
    imap = np.zeros(SHAPE, dtype=np.uint16)
    imap[1], imap[2], imap[3] = 1, 2, NON_CLASS
    colour = np.zeros((h, w, 3), dtype=np.uint8)
    colour[1], colour[2], colour[3] = GREEN, RED, non_class_colour
    if not valid_tile:
        valid[:] = False
    for b in bands:
        b[~valid] = 0
    mask = np.where(valid == white_valid, 255, 0).astype(np.uint8)
    return bands, mask, imap, colour


def map_members(prefix, grid=(2, 2), invalid_frames=(3,), non_class_colour=GREEN, palette=False, gt_for_empty=True,
                m='003', white_valid=True):
    """(name, bytes) of every file of orthomosaic m under prefix (e.g. 'release/Tiles/RedEdge/003')."""
    rows, cols = grid
    out = []
    for frame in range(rows * cols):
        empty = frame in invalid_frames
        bands, mask, imap, colour = tile_arrays(frame, not empty, non_class_colour, white_valid)
        name = f'frame{frame:04d}.png'
        out += [(f'{prefix}/tile/{b}/{name}', png_bytes(a)) for b, a in zip(BANDS, bands)]
        out.append((f'{prefix}/mask/{name}', png_bytes(mask)))
        if gt_for_empty or not empty:
            out.append((f'{prefix}/groundtruth/{m}_frame{frame:04d}_GroundTruth_iMap.png', png_bytes(imap)))
            out.append((f'{prefix}/groundtruth/{m}_frame{frame:04d}_GroundTruth_color.png',
                        png_bytes(colour, palette)))
    return out


def zip_bytes(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        for name, data in members:
            zf.writestr(name, data)
    return buf.getvalue()


def write_archive(path, layout='folders', extra=(), **kw):
    """An archive like Tiles.zip: orthomosaic 003 as a folder ('folders'), as a zip of its own ('nested'), or both
    ('both'); a Sequoia folder that must be skipped; extra members."""
    members = []
    if layout in ('folders', 'both'):
        members += map_members('release/Tiles/RedEdge/003', **kw)
    if layout in ('nested', 'both'):
        members.append(('release/Tiles/RedEdge/003.zip', zip_bytes(map_members('003', **kw))))
    members.append(('release/Tiles/Sequoia/005/mask/frame0000.png', png_bytes(np.zeros(SHAPE, np.uint8))))
    path.write_bytes(zip_bytes(members + list(extra)))


def prepared(tmp_path, **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_archive(tmp_path / 'Tiles.zip', **kw)
    root = extract_rededge(tmp_path / 'Tiles.zip', tmp_path / 'work')
    summary = prepare(root, tmp_path / 'out', maps=('003',), grid=GRIDS, shape=SHAPE, expected={'003': 3})
    with np.load(tmp_path / 'out' / 'weedmap_003.npz') as d:
        return summary, {k: d[k] for k in d.files}


def test_extract_keeps_only_the_rededge_tiles(tmp_path):
    write_archive(tmp_path / 'Tiles.zip')
    root = extract_rededge(tmp_path / 'Tiles.zip', tmp_path / 'work')
    assert root == (tmp_path / 'work' / 'release' / 'Tiles' / 'RedEdge').resolve()
    assert not (tmp_path / 'work' / 'release' / 'Tiles' / 'Sequoia').exists()
    a, mode = read_png(root / '003' / 'groundtruth' / '003_frame0000_GroundTruth_iMap.png')
    assert a.dtype == np.uint16 and mode.startswith('I')


def test_extract_refuses_paths_leaving_the_work_folder(tmp_path):
    # four steps up from release/Tiles/RedEdge leave the work folder (three would still land inside it)
    write_archive(tmp_path / 'Tiles.zip', extra=[('release/Tiles/RedEdge/../../../../evil.txt', b'x')])
    with pytest.raises(ValueError, match='unsafe'):
        extract_rededge(tmp_path / 'Tiles.zip', tmp_path / 'work')


def test_macos_metadata_is_skipped(tmp_path):
    mac = [('__MACOSX/release/Tiles/RedEdge/003/mask/._frame0000.png', b'\x00\x05'),
           ('release/Tiles/RedEdge/003/groundtruth/._003_frame0000_GroundTruth_iMap.png', b'\x00\x05')]
    summary, d = prepared(tmp_path, extra=mac)
    assert not (tmp_path / 'work' / '__MACOSX').exists() and summary['maps']['003']['effective_tiles'] == 3


def test_prepare_packs_effective_tiles_with_their_place_and_labels(tmp_path):
    summary, d = prepared(tmp_path)
    assert list(d['ids']) == ['003_frame0000', '003_frame0001', '003_frame0002']  # frame 3 has no valid pixel
    assert list(d['row']) == [0, 0, 1] and list(d['col']) == [0, 1, 0]  # frame = row * columns + column
    x, y = d['x'], d['y']
    assert x.shape == (3, len(BANDS), *SHAPE) and x.dtype == np.uint8 and x[2, 4, 0, 0] == 52  # band NIR of frame 2
    assert list(y[0, :, 0]) == [0, 1, 2, 1]  # 10000 painted green: crop
    assert (y[:, :, -1] == IGNORE).all()  # invalid column
    m = summary['maps']['003']
    assert m['effective_tiles'] == 3 == m['effective_tiles_readme'] and m['tiles_with_nonblack_image'] == 3
    assert m['png_modes']['band'] == ['L uint8'] and m['png_modes']['colour'] == ['RGB']
    assert summary['labels']['crop_10000'] and summary['labels']['disagreeing_pixels'] == 0
    assert m['pixels']['crop'] == 3 * 2 * (SHAPE[1] - 1) and m['pixels']['ignored'] == 3 * SHAPE[0]
    assert json.loads((tmp_path / 'out' / 'prep_summary.json').read_text())['labels']['pixels_10000'] == 15
    assert summary['prep_version'] == PREP_VERSION and m['mask']['valid_value'] == 'white'
    assert m['mask']['black_share'] == {'white': 0.0, 'black': 1.0} and m['mask']['tiles_with'] == {'white': 3,
                                                                                                    'black': 4}


def test_masks_white_where_data_are_missing_give_the_same_data(tmp_path):
    _, ref = prepared(tmp_path / 'ref')
    summary, d = prepared(tmp_path / 'inverted', white_valid=False)
    for k in ('ids', 'row', 'col', 'x', 'y'):
        assert np.array_equal(d[k], ref[k]), k
    m = summary['maps']['003']
    assert m['mask']['valid_value'] == 'black' and m['effective_tiles'] == 3


def test_masks_that_do_not_separate_data_from_black_stop(tmp_path):
    members = map_members('release/Tiles/RedEdge/003')
    blank = png_bytes(np.full(SHAPE, 255, np.uint8))  # every mask all white: valid and missing data on the same side
    members = [(n, blank if '/mask/' in n else data) for n, data in members]
    (tmp_path / 'Tiles.zip').write_bytes(zip_bytes(members))
    root = extract_rededge(tmp_path / 'Tiles.zip', tmp_path / 'work')
    with pytest.raises(ValueError, match='does not separate'):
        prepare(root, tmp_path / 'out', maps=('003',), grid=GRIDS, shape=SHAPE, expected={'003': 3})


def test_mask_polarity_by_hand():
    side, share = mask_polarity({'white_black': 990, 'white_content': 10, 'black_black': 3, 'black_content': 997})
    assert side == 'black' and share == {'white': 0.99, 'black': 0.003}
    assert mask_polarity({'white_black': 0, 'white_content': 50})[0] == 'white'  # no black side at all
    with pytest.raises(ValueError):
        mask_polarity({'white_black': 40, 'white_content': 60, 'black_black': 30, 'black_content': 70})
    with pytest.raises(ValueError):  # a clean side, but the other side is not mostly black
        mask_polarity({'white_black': 1, 'white_content': 99, 'black_black': 40, 'black_content': 60})


@pytest.mark.parametrize('layout', ['nested', 'both'])
def test_one_zip_per_orthomosaic_gives_the_same_data(tmp_path, layout):
    _, ref = prepared(tmp_path / 'ref')
    summary, d = prepared(tmp_path / layout, layout=layout)
    for k in ('ids', 'row', 'col', 'x', 'y'):
        assert np.array_equal(d[k], ref[k]), k
    folder = summary['maps']['003']['folder']
    assert ('_unzipped' in folder) == (layout == 'nested')  # a folder present in the archive is preferred


@pytest.mark.parametrize('same', [True, False])
def test_an_orthomosaic_found_twice_needs_the_same_files(tmp_path, same):
    """004 exists only as a zip, so the zips are opened; 003 is then found as a folder and in its zip."""
    copy = map_members('003')
    if not same:
        copy.append(('003/mask/frame0099.png', png_bytes(np.zeros(SHAPE, np.uint8))))
    members = map_members('release/Tiles/RedEdge/003') + [
        ('release/Tiles/RedEdge/003.zip', zip_bytes(copy)),
        ('release/Tiles/RedEdge/004.zip', zip_bytes(map_members('004', m='004')))]
    (tmp_path / 'Tiles.zip').write_bytes(zip_bytes(members))
    root = extract_rededge(tmp_path / 'Tiles.zip', tmp_path / 'work')
    if not same:
        with pytest.raises(ValueError, match='different files'):
            find_map_dirs(root, maps=('003', '004'))
        return
    found = find_map_dirs(root, maps=('003', '004'))
    assert found['003'] == root / '003' and '004_unzipped' in str(found['004'])  # the archive's folder preferred


def test_palette_colour_images_and_missing_ground_truth_of_empty_tiles(tmp_path):
    summary, d = prepared(tmp_path, palette=True, gt_for_empty=False)
    assert list(d['y'][0, :, 0]) == [0, 1, 2, 1] and summary['maps']['003']['png_modes']['colour'] == ['P']
    assert summary['labels']['disagreeing_pixels'] == 0


def test_label_10000_not_green_is_ignored(tmp_path):
    summary, d = prepared(tmp_path, non_class_colour=RED)
    assert (d['y'][:, 3, :-1] == IGNORE).all()
    assert not summary['labels']['crop_10000'] and summary['labels']['green_share_of_10000'] == 0.0


def test_label_rule_and_colours_by_hand():
    rule = label_rule({(0, 0): 90, (1, 1): 5, (2, 1): 5, (NON_CLASS, 1): 999, (NON_CLASS, 0): 1})
    assert rule['crop_10000'] and rule['disagreeing_pixels'] == 5 and rule['disagreeing_share'] == 0.05
    assert not label_rule({(NON_CLASS, 1): 998, (NON_CLASS, 0): 2})['crop_10000']
    assert not label_rule({(0, 0): 4})['crop_10000']  # no 10000 at all
    c = np.array([[BLACK, GREEN, RED, (1, 2, 3)]], dtype=np.uint8)
    assert list(colour_class(c)[0]) == [0, 1, 2, -1]
    assert GRID['003'] == (17, 12)  # the test orthomosaic: 204 frames


def test_check_download(tmp_path):
    f = tmp_path / 'a.bin'
    f.write_bytes(b'weedmap')
    check_download(f, size=7, md5=hashlib.md5(b'weedmap').hexdigest())
    with pytest.raises(ValueError, match='bytes'):
        check_download(f, size=8, md5='x')
    with pytest.raises(ValueError, match='MD5'):
        check_download(f, size=7, md5='0' * 32)
    with pytest.raises(ValueError, match='missing'):
        check_download(tmp_path / 'none.bin', size=7, md5='x')


def test_fetch_resumes_checks_and_deletes_bad_files(tmp_path):
    good = b'weedmap tiles'
    size, md5 = len(good), hashlib.md5(good).hexdigest()
    dest = tmp_path / 'Tiles.zip'
    calls = []

    def curl(data):
        def run(cmd):
            calls.append(cmd)
            assert '--fail' in cmd and cmd[cmd.index('-C') + 1] == '-'  # resume, and never save an error page
            dest.write_bytes(data)
        return run
    fetch(dest, 'u', size, md5, runner=curl(good))
    assert dest.read_bytes() == good and len(calls) == 1
    fetch(dest, 'u', size, md5, runner=curl(b'never called'))  # complete and checked: curl is not run again
    assert len(calls) == 1
    dest.write_bytes(good + b'garbage')  # larger than the archive: deleted before curl runs
    fetch(dest, 'u', size, md5, runner=curl(good))
    assert dest.read_bytes() == good
    dest.unlink()
    with pytest.raises(ValueError, match='MD5'):
        fetch(dest, 'u', size, md5, runner=curl(b'weedmap TILES'))  # same size, other bytes
    assert not dest.exists()  # deleted, so that the next attempt starts again
