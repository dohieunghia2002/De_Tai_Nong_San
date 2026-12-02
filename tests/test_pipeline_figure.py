"""Text of the pipeline figure (scripts/make_pipeline_figure.py): each explanation must quote the threshold that
actually decided the cell under decision.decide_conformal, for crossed and uncrossed thresholds."""
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip('PIL')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import make_pipeline_figure as F  # noqa: E402
from src.weeds.decision import DEFER, NO_SPRAY, SPRAY, decide_conformal  # noqa: E402


def cell(s, lo, hi):
    return {'cell': 0, 's': s, 'lam_lo': lo, 'lam_hi': hi, 'decision': int(decide_conformal([s], lo, hi)[0])}


@pytest.mark.parametrize('lo, hi', [(0.0097, 0.0078), (0.005, 0.02)])  # crossed (as in run 2), not crossed
def test_explanation_quotes_the_binding_threshold(lo, hi):
    low, high = F.pct(min(lo, hi)), F.pct(max(lo, hi))
    spray, no_spray, defer = cell(0.03, lo, hi), cell(0.001, lo, hi), cell((lo + hi) / 2, lo, hi)
    assert (spray['decision'], no_spray['decision'], defer['decision']) == (SPRAY, NO_SPRAY, DEFER)
    assert high in F.explanation(spray) and low not in F.explanation(spray)
    assert low in F.explanation(no_spray) and high not in F.explanation(no_spray)
    text = F.explanation(defer)
    assert text.index(low) < text.index(high)  # 'giữa ngưỡng không phun <low> và ngưỡng phun <high>'


def test_explanation_with_too_few_calibration_cells():
    c = cell(0.01, -math.inf, 0.02)  # 'need' can never be ruled out
    assert c['decision'] == DEFER
    text = F.explanation(c)
    assert 'inf' not in text and 'quá ít ô' in text and 'ngưỡng không phun' in text


def test_same_treats_missing_values_alike():
    assert F.same(float('nan'), None) and F.same(0.1, 0.1 + 1e-12)
    assert not F.same(0.1, None) and not F.same(0.1, 0.2)


def test_pct_rounds_halves_up():
    # shares of 40 000 pixels whose percentage ends in 5: Python's own rounding gave 0,14 %, 0,40 % and 0,07 %
    assert F.pct(58 / 40000) == '0,15' and F.pct(162 / 40000) == '0,41' and F.pct(30 / 40000) == '0,08'
    assert F.pct(70 / 40000) == '0,18' and F.pct(0.0089) == '0,89'


def test_wrap_keeps_every_word_and_the_width():
    from PIL import Image, ImageDraw
    d = ImageDraw.Draw(Image.new('RGB', (10, 10)))
    f = F.font(29)
    text = 'Each 0.5 m × 0.5 m cell: spray, no spray or defer → spray map of the whole field'
    lines = F.wrap(d, text, f, 400)
    assert ' '.join(lines) == text and len(lines) > 1
    assert all(d.textlength(line, font=f) <= 400 for line in lines)
    assert F.wrap(d, 'averyveryverylongword', f, 10) == ['averyveryverylongword']  # a word is never split
    assert F.s(20) == 20 and not F.PAPER  # the module keeps the report's sizes unless --paper sets them


def test_paper_width_scales_the_text_and_keeps_the_65_in_figure(monkeypatch):
    for name in ('SCALE', 'PAPER', 'IMG', 'GAP_X', 'COLS', 'W', 'Y_TAG', 'Y_TITLE', 'Y_IMG', 'ZOOM'):
        monkeypatch.setattr(F, name, getattr(F, name))  # set_paper changes module globals: restored after the test
    F.set_paper()
    assert (F.SCALE, F.ZOOM, F.Y_TAG, F.Y_TITLE, F.Y_IMG) == (1.45, 1.0, 14, 66, 162)  # the 29/11 paper figure
    F.set_paper(4.8)  # the LNCS text width (12.2 cm)
    assert F.ZOOM == pytest.approx(6.5 / 4.8) and F.SCALE == pytest.approx(1.45 * 6.5 / 4.8)
    pt_per_px = 4.8 * 72 / F.W
    assert F.s(20) * pt_per_px == pytest.approx(7.0, abs=0.2)  # captions about 7 pt in print, as at 6.5 in
