"""Exercise training controls independently of large pretrained models."""

import pytest
import torch

from aura.evaluation import compute_metrics
from aura.training import MetricsTracker, Trainer


class Tiny(torch.nn.Module):
    freeze_backbone_flag = True

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(1, 3)

    def forward(self, pixel_values, labels):
        logits = self.head(pixel_values)
        return {"logits": logits, "loss": torch.nn.functional.cross_entropy(logits, labels)}


def batches():
    return [{"pixel_values": torch.tensor([[float(i)]]), "labels": torch.tensor([i])}
            for i in range(3)]


def test_accumulation_flushes_partial_group_and_clips_before_each_step(tmp_path, monkeypatch):
    seen = []
    clip = torch.nn.utils.clip_grad_norm_

    def record(params, limit, **kw):
        seen.append(limit)
        return clip(params, limit, **kw)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", record)
    model = Tiny()
    trainer = Trainer(model, batches(), epochs=1, gradient_accumulation_steps=2,
                      max_grad_norm=0.1, checkpoint_dir=tmp_path, log_dir=tmp_path / "logs")
    result = trainer.fit()
    assert seen == [0.1, 0.1]
    assert trainer.optimizer.state[model.head.weight]["step"].item() == 2
    assert result["state"]["is_frozen"] is True
    assert result["state"]["recent_transitions"][0]["to"] == "warmup_frozen"


def test_macro_f1_counts_classes_missing_from_batch():
    tracker = MetricsTracker()
    tracker.update(0.0, torch.eye(3)[:2], torch.tensor([0, 1]))
    expected = compute_metrics([0, 1], [0, 1], target_names=["a", "b", "c"])
    assert tracker.get_summary().macro_f1 == expected.f1_macro == pytest.approx(2 / 3)


def test_ranking_ignores_patience_threshold_and_preserves_top_k(tmp_path, monkeypatch):
    from aura.training import MetricsSummary

    trainer = Trainer(Tiny(), batches(), batches(), epochs=3, save_top_k=2,
                      early_stopping_enabled=False, early_stopping_min_delta=0.001,
                      checkpoint_dir=tmp_path, log_dir=tmp_path / "logs")
    scores = iter([0.4, 0.4009, 0.4005])
    monkeypatch.setattr(trainer, "validate", lambda: MetricsSummary(1., .5, 3, 0., next(scores)))
    trainer.fit()
    assert torch.load(tmp_path / "best.pt", weights_only=True)["epoch"] == 2
    assert torch.load(tmp_path / "best-2.pt", weights_only=True)["epoch"] == 3
    assert not (tmp_path / "best-3.pt").exists()
    assert trainer.early_stopping.counter == 2
    other = Trainer(Tiny(), batches(), batches(), checkpoint_dir=tmp_path / "new",
                    log_dir=tmp_path / "logs")
    with pytest.raises(ValueError, match="same checkpoint directory"):
        other.resume(tmp_path / "latest.pt")
    if other.writer is not None:
        other.writer.close()
