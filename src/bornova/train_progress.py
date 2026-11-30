"""One-line overall progress for Ultralytics training (detect and classify).

    model.add_callback('on_fit_epoch_end', progress_callback())

Ultralytics' EarlyStopping already counts epochs from 1 (stopper.best_epoch is 1-based).
The remaining time is shown as a range: at least (no further improvement, early stop) to
at most (all epochs run).
"""
from __future__ import annotations

import time


def progress_callback(metric: str | None = None, width: int = 20):
    t0 = time.time()

    def cb(trainer):
        e, E = trainer.epoch + 1, trainer.epochs
        el = (time.time() - t0) / 60
        m = trainer.metrics
        key = metric or ('metrics/mAP50(B)' if 'metrics/mAP50(B)' in m else 'metrics/accuracy_top1')
        st = trainer.stopper
        wait = max(e - st.best_epoch, 0)
        least = min(E - e, max(st.patience - wait, 0))
        bar = '█' * int(width * e / E) + '░' * (width - int(width * e / E))
        print(f'\n{bar}  {e}/{E} epoch | {el:.0f} min | {key.split("/")[-1]} {m.get(key, float("nan")):.3f} '
              f'(best epoch {st.best_epoch}) | early stop {wait}/{st.patience} | '
              f'left: at least ~{el / e * least:.0f}, at most ~{el / e * (E - e):.0f} min\n', flush=True)

    return cb
