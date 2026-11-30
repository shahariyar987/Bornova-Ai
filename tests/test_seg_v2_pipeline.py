"""Segmentation v2 pipeline end to end with fake models, and the training progress line."""
import types

import numpy as np

from bornova.preprocess import orient
from bornova.preprocess.seg_v2_pipeline import PhonePagePipeline
from bornova.train_progress import progress_callback


def _sibling(name):
    import importlib.util, os
    spec = importlib.util.spec_from_file_location('_' + name, os.path.join(os.path.dirname(__file__), name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FakeCls = _sibling('test_seg_v2_orient_aug').FakeCls
FakeDet = _sibling('test_seg_v2_page_words').FakeDet


def test_pipeline_rotated_photo():
    import cv2
    page = np.full((800, 600, 3), 225, np.uint8)
    page[:40, :40] = 0                                          # orientation marker for FakeCls
    boxes = []
    for li in range(3):
        for wi in range(3):
            x, y = 80 + wi * 160, 150 + li * 150
            cv2.rectangle(page, (x, y), (x + 120, y + 45), (30, 30, 30), -1)
            boxes.append([x - 3, y - 3, x + 123, y + 48])
    photo = orient.rotate(page, 1)                              # user sent it turned 90 degrees
    pipe = PhonePagePipeline(orient_model=FakeCls(), word_model=FakeDet(page.shape, boxes))
    out = pipe(photo)
    assert out['orientation'] == 'r090' and out['page'].shape == page.shape
    assert len(out['lines']) == 3 and all(len(o['idx']) == 3 for o in out['lines'])
    assert len(out['crops']) == 9 and out['clean'].ndim == 2


def test_progress_line(capsys):
    cb = progress_callback()
    tr = types.SimpleNamespace(epoch=9, epochs=60, metrics={'metrics/mAP50(B)': 0.9},
                               stopper=types.SimpleNamespace(best_epoch=7, patience=15))
    cb(tr)
    s = capsys.readouterr().out
    assert '10/60' in s and 'best epoch 7' in s and 'early stop 3/15' in s and 'at least' in s
