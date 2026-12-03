import pandas as pd
from lightning.pytorch import Callback


class ScoreWriter(Callback):
    """During `test`, collect one score per hit and write (event_nr, measurement_id, score) to a CSV."""

    def __init__(self, path: str = "logs/alice3_scores.csv"):
        super().__init__()
        self.path = path
        self.rows = []

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, *args):
        _, targets = batch
        _, preds, _ = outputs
        task = preds["final"]["hit_filter"]
        prob = task["hit_on_valid_particle_prob"].detach().float().cpu().numpy().reshape(-1)
        keep = task["hit_on_valid_particle"].detach().cpu().numpy().reshape(-1)
        label = targets["hit_on_valid_particle"].detach().cpu().numpy().reshape(-1)

        # batch_size=None and shuffle=False, so batch_idx is the event's index in the dataset
        dataset = trainer.datamodule.test_dataset
        name = dataset.event_names[batch_idx]
        hits = pd.read_parquet(dataset.dirpath / f"{name}-hits.parquet")
        assert len(hits) == len(prob), f"{name}: {len(hits)} hits in parquet but {len(prob)} scores"

        self.rows.append(
            pd.DataFrame(
                {
                    "event_nr": int(name.replace("event", "")),
                    "measurement_id": hits["measurement_id"].to_numpy(),
                    "score": prob,
                    "keep": keep,
                    "label": label,
                }
            )
        )

    def on_test_end(self, trainer, pl_module):
        pd.concat(self.rows).to_csv(self.path, index=False)
        print(f"Wrote {sum(len(r) for r in self.rows)} scores to {self.path}")
