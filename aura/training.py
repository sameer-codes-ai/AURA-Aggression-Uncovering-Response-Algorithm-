"""Training engine, checkpoint manager, early stopping, and metric logging for AURA."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable

from aura.dataset import AURAVideoDataset, create_dataloader

LOGGER = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False
    class nn:  # type: ignore[no-redef]
        Module = object
    DataLoader = Any  # type: ignore[misc, assignment]

try:
    from torch.utils.tensorboard import SummaryWriter
    _TENSORBOARD_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TENSORBOARD_AVAILABLE = False
    SummaryWriter = Any  # type: ignore[misc, assignment]

try:
    from tqdm import tqdm
    _TQDM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TQDM_AVAILABLE = False


class EarlyStopping:
    """Early stopping callback to halt training when validation metric stops improving."""

    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.001,
        mode: str = "min",
    ) -> None:
        """Initialize early stopping.

        Args:
            patience: Number of epochs with no improvement after which training is stopped.
            min_delta: Minimum change in monitored metric to qualify as an improvement.
            mode: One of 'min' (e.g., loss) or 'max' (e.g., accuracy).
        """
        if mode not in {"min", "max"}:
            raise ValueError("mode must be either 'min' or 'max'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score: float | None = None
        self.should_stop = False

    def step(self, current_val: float) -> bool:
        """Evaluate current validation metric. Return True if this is the best score so far."""
        if self.best_score is None:
            self.best_score = current_val
            return True

        if self.mode == "min":
            improved = current_val < (self.best_score - self.min_delta)
        else:
            improved = current_val > (self.best_score + self.min_delta)

        if improved:
            self.best_score = current_val
            self.counter = 0
            return True
        else:
            self.counter += 1
            LOGGER.info("EarlyStopping counter: %d out of %d", self.counter, self.patience)
            if self.counter >= self.patience:
                self.should_stop = True
            return False


class CheckpointManager:
    """Utility for saving, restoring, and managing training checkpoints."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        filename: str,
        model: Any,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        epoch: int = 0,
        metrics: dict[str, float] | None = None,
        extra_config: dict[str, Any] | None = None,
    ) -> Path:
        """Save a PyTorch training checkpoint."""
        if not _TORCH_AVAILABLE or model is None:
            LOGGER.warning("PyTorch not available; checkpoint save skipped.")
            path = self.checkpoint_dir / filename
            path.write_text(json.dumps({"epoch": epoch, "metrics": metrics or {}}), encoding="utf-8")
            return path

        model_state = (
            model.model.state_dict()
            if hasattr(model, "model") and hasattr(model.model, "state_dict")
            else model.state_dict()
        )

        checkpoint_data = {
            "epoch": epoch,
            "model_state_dict": model_state,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "metrics": metrics or {},
            "config": extra_config or {},
            "timestamp": time.time(),
        }

        target_path = self.checkpoint_dir / filename
        torch.save(checkpoint_data, target_path)
        LOGGER.info("Checkpoint saved to: %s", target_path)
        return target_path

    def load_checkpoint(
        self,
        checkpoint_path: str | Path,
        model: Any,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        device: torch.device | str = "cpu",
    ) -> dict[str, Any]:
        """Restore model, optimizer, and scheduler states from a checkpoint file."""
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required to load checkpoints.")

        path = Path(checkpoint_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file does not exist: {path}")

        checkpoint = torch.load(path, map_location=device)

        if hasattr(model, "model") and hasattr(model.model, "load_state_dict"):
            model.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        LOGGER.info("Successfully loaded checkpoint from: %s (epoch %d)", path, checkpoint.get("epoch", 0))
        return checkpoint


@dataclass
class MetricsSummary:
    """Epoch metric summary."""

    loss: float
    accuracy: float
    total_samples: int
    duration_seconds: float


class MetricsTracker:
    """Helper for accumulating running batch loss and accuracy metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total_loss = 0.0
        self.correct_predictions = 0
        self.total_samples = 0
        self.start_time = time.time()

    def update(self, loss: float, logits: Any, labels: Any) -> None:
        batch_size = len(labels)
        self.total_loss += loss * batch_size
        self.total_samples += batch_size

        if _TORCH_AVAILABLE and isinstance(logits, torch.Tensor) and isinstance(labels, torch.Tensor):
            preds = torch.argmax(logits, dim=-1)
            self.correct_predictions += (preds == labels).sum().item()
        elif hasattr(logits, "argmax"):
            preds = logits.argmax(axis=-1)
            self.correct_predictions += int((preds == labels).sum())

    def get_summary(self) -> MetricsSummary:
        if self.total_samples == 0:
            return MetricsSummary(0.0, 0.0, 0, 0.0)
        avg_loss = self.total_loss / self.total_samples
        accuracy = self.correct_predictions / self.total_samples
        duration = time.time() - self.start_time
        return MetricsSummary(avg_loss, accuracy, self.total_samples, duration)


class Trainer:
    """Training orchestration engine for AURA VideoMAE transfer learning."""

    def __init__(
        self,
        model: Any,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader | None = None,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        epochs: int = 10,
        device: str = "cpu",
        checkpoint_dir: str | Path = "checkpoints",
        log_dir: str | Path = "logs",
        early_stopping_patience: int = 3,
        unfreeze_epoch: int | None = None,
    ) -> None:
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.epochs = epochs
        self.device = torch.device(device) if _TORCH_AVAILABLE else "cpu"
        self.unfreeze_epoch = unfreeze_epoch

        self.checkpoint_manager = CheckpointManager(checkpoint_dir)
        self.early_stopping = EarlyStopping(patience=early_stopping_patience, mode="min")

        if _TORCH_AVAILABLE and optimizer is None and hasattr(model, "parameters"):
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            self.optimizer = torch.optim.AdamW(trainable_params, lr=5e-5, weight_decay=0.01)
        else:
            self.optimizer = optimizer

        self.scheduler = scheduler

        if _TENSORBOARD_AVAILABLE:
            log_path = Path(log_dir).resolve()
            log_path.mkdir(parents=True, exist_ok=True)
            self.writer: SummaryWriter | None = SummaryWriter(str(log_path))
        else:
            self.writer = None

        if _TORCH_AVAILABLE and hasattr(model, "to"):
            model.to(self.device)

    def train_epoch(self, epoch: int) -> MetricsSummary:
        """Run one training epoch."""
        tracker = MetricsTracker()
        if hasattr(self.model, "train"):
            self.model.train()

        dataloader_iter = (
            tqdm(self.train_dataloader, desc=f"Train Epoch [{epoch}/{self.epochs}]", leave=False)
            if _TQDM_AVAILABLE
            else self.train_dataloader
        )

        for batch_idx, batch in enumerate(dataloader_iter, start=1):
            if not _TORCH_AVAILABLE:
                continue

            pixel_values = batch["pixel_values"].to(self.device)
            labels = batch["labels"].to(self.device)

            if self.optimizer is not None:
                self.optimizer.zero_grad()

            outputs = self.model(pixel_values=pixel_values, labels=labels)
            loss = outputs["loss"]
            logits = outputs["logits"]

            if loss is not None and self.optimizer is not None:
                loss.backward()
                self.optimizer.step()

            loss_val = loss.item() if loss is not None else 0.0
            tracker.update(loss_val, logits, labels)

            if _TQDM_AVAILABLE and hasattr(dataloader_iter, "set_postfix"):
                current_summary = tracker.get_summary()
                dataloader_iter.set_postfix(
                    loss=f"{current_summary.loss:.4f}",
                    acc=f"{current_summary.accuracy:.4f}",
                )

        if self.scheduler is not None:
            self.scheduler.step()

        return tracker.get_summary()

    def validate(self) -> MetricsSummary:
        """Run validation evaluation pass."""
        tracker = MetricsTracker()
        if self.val_dataloader is None:
            return tracker.get_summary()

        if hasattr(self.model, "eval"):
            self.model.eval()

        if _TORCH_AVAILABLE:
            dataloader_iter = (
                tqdm(self.val_dataloader, desc="Validation Pass", leave=False)
                if _TQDM_AVAILABLE
                else self.val_dataloader
            )

            with torch.no_grad():
                for batch in dataloader_iter:
                    pixel_values = batch["pixel_values"].to(self.device)
                    labels = batch["labels"].to(self.device)
                    outputs = self.model(pixel_values=pixel_values, labels=labels)
                    loss_val = outputs["loss"].item() if outputs["loss"] is not None else 0.0
                    tracker.update(loss_val, outputs["logits"], labels)

                    if _TQDM_AVAILABLE and hasattr(dataloader_iter, "set_postfix"):
                        current_summary = tracker.get_summary()
                        dataloader_iter.set_postfix(
                            val_loss=f"{current_summary.loss:.4f}",
                            val_acc=f"{current_summary.accuracy:.4f}",
                        )

        return tracker.get_summary()

    def fit(self, start_epoch: int = 1) -> dict[str, Any]:
        """Execute full training and validation across epochs."""
        LOGGER.info("Starting VideoMAE training from epoch %d to %d on device: %s", start_epoch, self.epochs, self.device)
        best_val_loss = float("inf")
        history: list[dict[str, Any]] = []

        for epoch in range(start_epoch, self.epochs + 1):
            if self.unfreeze_epoch is not None and epoch == self.unfreeze_epoch:
                LOGGER.info("Epoch %d: Unfreezing VideoMAE backbone for fine-tuning.", epoch)
                if hasattr(self.model, "unfreeze_backbone"):
                    self.model.unfreeze_backbone()
                    # Re-initialize optimizer for all parameters
                    if _TORCH_AVAILABLE and hasattr(self.model, "parameters"):
                        self.optimizer = torch.optim.AdamW(
                            [p for p in self.model.parameters() if p.requires_grad],
                            lr=1e-5,
                            weight_decay=0.01,
                        )

            train_summary = self.train_epoch(epoch)
            val_summary = self.validate()

            metrics = {
                "epoch": epoch,
                "train_loss": train_summary.loss,
                "train_acc": train_summary.accuracy,
                "val_loss": val_summary.loss,
                "val_acc": val_summary.accuracy,
            }
            history.append(metrics)

            LOGGER.info(
                "Epoch [%d/%d] - Train Loss: %.4f, Train Acc: %.4f | Val Loss: %.4f, Val Acc: %.4f (%.1fs)",
                epoch,
                self.epochs,
                train_summary.loss,
                train_summary.accuracy,
                val_summary.loss,
                val_summary.accuracy,
                train_summary.duration_seconds,
            )

            if self.writer is not None:
                self.writer.add_scalar("Loss/train", train_summary.loss, epoch)
                self.writer.add_scalar("Accuracy/train", train_summary.accuracy, epoch)
                self.writer.add_scalar("Loss/val", val_summary.loss, epoch)
                self.writer.add_scalar("Accuracy/val", val_summary.accuracy, epoch)

            is_best = self.early_stopping.step(val_summary.loss)
            if is_best:
                best_val_loss = val_summary.loss
                self.checkpoint_manager.save_checkpoint(
                    "best.pt",
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch=epoch,
                    metrics=metrics,
                )

            self.checkpoint_manager.save_checkpoint(
                "latest.pt",
                self.model,
                self.optimizer,
                self.scheduler,
                epoch=epoch,
                metrics=metrics,
            )

            if self.early_stopping.should_stop:
                LOGGER.info("Early stopping triggered at epoch %d.", epoch)
                break

        if self.writer is not None:
            self.writer.close()

        return {"best_val_loss": best_val_loss, "history": history}
