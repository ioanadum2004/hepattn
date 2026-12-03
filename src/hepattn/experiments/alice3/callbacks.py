import json
import time
from pathlib import Path

from lightning.pytorch import Callback


class MetricsLog(Callback):
    """Append callback_metrics to a JSON-lines file after every train/val epoch."""

    def __init__(self, path: str = "logs/alice3_metrics.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _dump(self, trainer, stage):
        row = {"stage": stage, "epoch": trainer.current_epoch, "step": trainer.global_step, "time": time.time()}
        for k, v in trainer.callback_metrics.items():
            try:
                row[k] = float(v)
            except (TypeError, ValueError):
                pass
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def on_train_epoch_end(self, trainer, pl_module):
        self._dump(trainer, "train")

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._dump(trainer, "val")
