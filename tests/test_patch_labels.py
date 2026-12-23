"""Labels inside the patches of the verified counterfactual explanations (src.weeds.patch_labels): the counts on a
small tile by hand, and on the real test cells: each cell's patches are its first k, the cell pixels are those of the
decision score s and of the label w, and results/weeds_patch_labels is up to date."""
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.weeds.data import load_split, to_3class
from src.weeds.decision import DEFER, SPRAY, cell_table
from src.weeds.patch_labels import PROBS, RUNS, K_COLUMN, cell_row, explanation_patches, run

ZIP = Path(os.environ.get('WEEDSGALORE_ZIP', 'data/weedsgalore/weedsgalore-dataset.zip'))
STORED = Path('results/weeds_patch_labels')
MODEL = PROBS / 'dlv3p_msi_3' / 'probs_test.npz'
HAVE_DATA = ZIP.exists() and MODEL.exists() and all((d / 'cfcheck_cells.csv').exists() for d in RUNS.values())


def test_cell_row_by_hand():
    # a 40 x 40 tile, 20 px cells (2 x 2), 10 px patches (4 x 4 grid); cell 1 is rows 0-19, columns 20-39, and holds
    # patches 2, 3, 6, 7
    y3 = np.zeros((40, 40), np.uint8)
    pred = np.zeros((40, 40), bool)
    pred[0:10, 30:40] = True                     # patch 3: 100 predicted weed pixels
    y3[0:6, 30:40], y3[6:8, 30:40] = 2, 1        # 60 labelled weed, 20 maize, 20 soil
    pred[10:15, 20:30] = True                    # patch 6: 50 predicted weed pixels, all on soil
    pred[10, 30:40], y3[10, 30:40] = True, 2     # patch 7 (not in the explanation): 10 predicted and labelled weed
    y3[30:40, 0:10] = 2                          # another cell: never counted
    r = cell_row(y3, pred, 1, [3, 6], cell=20, patch=10)
    assert r == {'k': 2, 'pixels': 200, 'labelled_weed': 60, 'pred': 150, 'pred_weed': 60, 'pred_crop': 20,
                 'patches_labelled_weed': 1, 'patches_pred': 2, 'cell_pred': 160, 'cell_pred_weed': 70,
                 'cell_pred_crop': 20, 'cell_labelled_weed': 70}
    with pytest.raises(ValueError, match='outside cell 1'):
        cell_row(y3, pred, 1, [3, 0], cell=20, patch=10)


def test_explanation_patches():
    row = pd.Series({'tile': 't', 'cell': 0, 'patches': '5 9 1 4', 'k_not_spray_model': 2.0,
                     'k_no_spray_model': np.nan})
    assert explanation_patches(row, 'k_not_spray_model') == [5, 9]
    assert explanation_patches(row, 'k_no_spray_model') is None
    row['k_not_spray_model'] = 5.0
    with pytest.raises(ValueError, match='only 4 patches'):
        explanation_patches(row, 'k_not_spray_model')


@pytest.fixture(scope='module')
def res(tmp_path_factory):
    if not HAVE_DATA:
        pytest.skip('needs the WeedsGalore zip, the stored maps of dlv3p_msi_3 and the counterfactual check results')
    return run(ZIP, tmp_path_factory.mktemp('patch_labels'))


def test_every_explanation_is_its_first_k_patches(res):
    cells = res['patch_labels_cells']
    for name, folder in RUNS.items():
        cf = pd.read_csv(folder / 'cfcheck_cells.csv')
        got = cells[cells['run'] == name]
        for dec, col in K_COLUMN.items():
            assert (got['decision'] == dec).sum() == (cf['decision'] == dec).sum()
            assert got.loc[got['decision'] == dec, 'k'].sum() == cf.loc[cf['decision'] == dec, col].sum()
    p = res['patch_labels'].set_index(['run', 'decision'])
    assert p.loc[('bare_soil', SPRAY), 'cells'] == 174 and p.loc[('bare_soil', DEFER), 'cells'] == 7


def test_cell_pixels_are_those_of_s_and_w(res):
    lab = load_split(ZIP, 'test')
    with np.load(MODEL) as z:
        c = cell_table(np.asarray(lab['ids']), to_3class(lab['y']), z['p_crop'], z['p_weed'], 200)
    index = {t: i for i, t in enumerate(lab['ids'])}
    cells = res['patch_labels_cells']
    row = cells['tile'].map(index).to_numpy() * 9 + cells['cell'].to_numpy()
    assert (c['tile'].to_numpy()[row] == cells['tile'].to_numpy()).all()
    assert np.allclose(cells['cell_pred'] / 200 ** 2, c['s'].to_numpy()[row], rtol=0, atol=1e-12)
    assert np.allclose(cells['cell_labelled_weed'] / 200 ** 2, c['w'].to_numpy()[row], rtol=0, atol=1e-12)


def test_stored_results_are_up_to_date(res):
    if not STORED.exists():
        pytest.skip('results/weeds_patch_labels not written yet')
    for key, d in res.items():
        stored = pd.read_csv(STORED / f'{key}.csv')
        fresh = pd.read_csv(io.StringIO(d.to_csv(index=False, lineterminator='\n')))
        pd.testing.assert_frame_equal(stored, fresh, obj=key)
