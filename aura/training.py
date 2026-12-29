"""Training engine, checkpoint manager, early stopping, and metric logging for AURA."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import file_digest
import json
import logging
import math
import shutil
from pathlib import Path
import time
from typing import Any, Callable
from uuid import uuid4

from aura.dataset import AURAVideoDataset, create_dataloader
from aura.provenance import model_contract, validate_checkpoint
from aura.state import TrainingState, TrainingStateMachine

LOGGER = logging.getLogger(__name__)
PENDING_VALIDATION_CHECKPOINT = "pending-validation.pt"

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
        enabled: bool = True,
    ) -> None:
        """Initialize early stopping.

        Args:
            patience: Number of epochs with no improvement after which training is stopped.
            min_delta: Minimum change in monitored metric to qualify as an improvement.
            mode: One of 'min' (e.g., loss) or 'max' (e.g., accuracy).
            enabled: Whether a plateau should stop training. Best-score tracking
                remains active when disabled.
        """
        if mode not in {"min", "max"}:
            raise ValueError("mode must be either 'min' or 'max'")
        if patience < 1 or min_delta < 0:
            raise ValueError("Patience must be positive and min_delta must be nonnegative.")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.enabled = enabled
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
            self.should_stop = False
            return True
        else:
            self.counter += 1
            if self.enabled:
                LOGGER.info("EarlyStopping counter: %d out of %d", self.counter, self.patience)
            else:
                LOGGER.info("Validation plateau: %d epoch(s); early stopping disabled.", self.counter)
            self.should_stop = self.enabled and self.counter >= self.patience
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
            "config": {**(extra_config or {}), "model_contract": model_contract(model)},
            "timestamp": time.time(),
        }

        target_path = self.checkpoint_dir / filename
        partial = target_path.with_name(f".{target_path.name}.{uuid4().hex}.partial")
        try:
            torch.save(checkpoint_data, partial)
            partial.replace(target_path)
        finally:
            partial.unlink(missing_ok=True)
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

        with path.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
            handle.seek(0)
            checkpoint = torch.load(handle, map_location=device, weights_only=True)
        validate_checkpoint(model, (checkpoint.get("config") or {}).get("model_contract"))
        checkpoint["checkpoint_sha256"] = digest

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
    macro_f1: float = 0.0


class MetricsTracker:
    """Helper for accumulating running batch loss, accuracy, and macro F1 metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.num_classes: int | None = None
        self.total_loss = 0.0
        self.correct_predictions = 0
        self.total_samples = 0
        self.start_time = time.time()
        self.all_preds: list[int] = []
        self.all_labels: list[int] = []

    def update(self, loss: float, logits: Any, labels: Any) -> None:
        if getattr(logits, "ndim", 0) == 2:
            self.num_classes = logits.shape[1]
        batch_size = len(labels)
        self.total_loss += loss * batch_size
        self.total_samples += batch_size

        if _TORCH_AVAILABLE and isinstance(logits, torch.Tensor) and isinstance(labels, torch.Tensor):
            preds = torch.argmax(logits, dim=-1)
            self.correct_predictions += (preds == labels).sum().item()
            self.all_preds.extend(preds.cpu().tolist())
            self.all_labels.extend(labels.cpu().tolist())
        elif hasattr(logits, "argmax"):
            preds = logits.argmax(axis=-1)
            self.correct_predictions += int((preds == labels).sum())
            self.all_preds.extend(list(preds))
            self.all_labels.extend(list(labels))
        elif isinstance(labels, (list, tuple)):
            self.all_labels.extend(list(labels))

    def get_summary(self, *, include_f1: bool = True) -> MetricsSummary:
        if self.total_samples == 0:
            return MetricsSummary(0.0, 0.0, 0, 0.0, 0.0)
        avg_loss = self.total_loss / self.total_samples
        accuracy = self.correct_predictions / self.total_samples
        duration = time.time() - self.start_time

        macro_f1 = 0.0
        if include_f1 and self.all_labels and self.all_preds:
            from sklearn.metrics import f1_score
            macro_f1 = float(f1_score(
                self.all_labels, self.all_preds, average="macro", zero_division=0,
                labels=list(range(self.num_classes)) if self.num_classes else None,
            ))

        return MetricsSummary(avg_loss, accuracy, self.total_samples, duration, macro_f1)


class Trainer:
    """Training orchestration engine for AURA VideoMAE transfer learning."""

    def __init__(
        self,
        model: Any,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader | None = None,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        learning_rate: float = 5e-5,
        weight_decay: float = 0.01,
        epochs: int = 10,
        device: str = "cpu",
        checkpoint_dir: str | Path = "checkpoints",
        log_dir: str | Path = "logs",
        early_stopping_patience: int = 3,
        early_stopping_min_delta: float = 0.001,
        unfreeze_epoch: int | None = None,
        monitor_metric: str = "val_f1",
        dataset_fingerprint: str | None = None,
        early_stopping_enabled: bool = True,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float | None = None,
        save_top_k: int = 1,
        experiment: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.epochs = epochs
        self.device = torch.device(device) if _TORCH_AVAILABLE else "cpu"
        self.unfreeze_epoch = unfreeze_epoch
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.monitor_metric = monitor_metric
        self.dataset_fingerprint = dataset_fingerprint
        if type(gradient_accumulation_steps) is not int or gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be a positive integer.")
        if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be positive or null.")
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        if type(save_top_k) is not int or save_top_k < 1:
            raise ValueError("save_top_k must be a positive integer.")
        self.save_top_k = save_top_k
        self.selected_score: float | None = None
        weights = getattr(model, "class_weights_tensor", None)
        self.experiment = {
            **(experiment or {}),
            "batch_size": getattr(train_dataloader, "batch_size", None),
            "sampler": type(getattr(train_dataloader, "sampler", None)).__name__,
            "loss_type": getattr(model, "loss_type", None),
            "class_weights": weights.detach().cpu().tolist() if weights is not None else None,
            "label_smoothing": getattr(model, "label_smoothing", None),
            "focal_gamma": getattr(model, "focal_gamma", None),
            "dropout_rate": getattr(model, "dropout_rate", None),
            "freeze_backbone": getattr(model, "freeze_backbone_flag", None),
            "learning_rate": learning_rate, "weight_decay": weight_decay,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "max_grad_norm": max_grad_norm, "save_top_k": save_top_k,
            "min_delta": early_stopping_min_delta,
        }

        self.checkpoint_manager = CheckpointManager(checkpoint_dir)
        stopping_mode = "max" if monitor_metric in {"val_f1", "val_acc"} else "min"
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience, min_delta=early_stopping_min_delta,
            mode=stopping_mode, enabled=early_stopping_enabled
        )
        self.history: list[dict[str, Any]] = []
        self.pending_validation: tuple[int, MetricsSummary] | None = None
        self.best_loss = float("inf")
        self.default_optimizer = optimizer is None
        self.log_dir = Path(log_dir).resolve()
        self.state_machine = TrainingStateMachine(
            total_epochs=self.epochs,
            unfreeze_epoch=self.unfreeze_epoch,
            initially_frozen=getattr(model, "freeze_backbone_flag", None),
        )

        if _TORCH_AVAILABLE and hasattr(model, "to"):
            model.to(self.device)
        if _TORCH_AVAILABLE and optimizer is None and hasattr(model, "parameters"):
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            self.optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
        else:
            self.optimizer = optimizer

        self.scheduler = scheduler

        if _TENSORBOARD_AVAILABLE:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.writer: SummaryWriter | None = SummaryWriter(str(self.log_dir))
        else:
            self.writer = None

    @property
    def state(self) -> TrainingState:
        """Return the current lifecycle state of the trainer."""
        return self.state_machine.current_state

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return a structured training state snapshot for DX, AX, and UI telemetry."""
        return self.state_machine.get_snapshot()

    def resume(self, path: str | Path) -> int:
        """Restore optimizer, epoch and early-stopping state as well as the weights."""
        if Path(path).resolve().parent != self.checkpoint_manager.checkpoint_dir:
            raise ValueError("Resume in the same checkpoint directory to preserve ranked checkpoints.")
        checkpoint = self.checkpoint_manager.load_checkpoint(path, self.model, device=self.device)
        epoch = int(checkpoint.get("epoch", 0))
        state = (checkpoint.get("config") or {}).get("trainer")
        params = dict(self.model.named_parameters())
        saved_fingerprint = (state or {}).get("dataset_fingerprint")
        saved_settings = (state or {}).get("experiment")
        if saved_settings is not None:
            changed = sorted(k for k in self.experiment.keys() | saved_settings.keys()
                             if self.experiment.get(k) != saved_settings.get(k))
            if changed:
                raise ValueError("Cannot resume with changed training settings: " + ", ".join(changed))
        else:
            LOGGER.warning("Legacy checkpoint: training settings cannot be fully verified.")
        if saved_fingerprint is not None and saved_fingerprint != self.dataset_fingerprint:
            raise ValueError("Cannot resume with a different dataset split manifest.")
        if not saved_fingerprint and self.dataset_fingerprint:
            LOGGER.warning("Resuming a checkpoint with unknown split provenance; metrics are exploratory.")
            self.dataset_fingerprint = None
        if state is None:
            LOGGER.warning("Legacy checkpoint: training history and early-stopping state are unavailable.")
            if self.unfreeze_epoch is not None and epoch >= self.unfreeze_epoch:
                self.model.unfreeze_backbone()
            optimizer_names = [name for name, param in params.items() if param.requires_grad]
        else:
            if state["monitor_metric"] != self.monitor_metric:
                raise ValueError("Cannot change the monitored metric when resuming training.")
            if state["unfreeze_epoch"] != self.unfreeze_epoch:
                raise ValueError("Cannot change the unfreeze epoch when resuming training.")
            if state.get("has_validation", self.val_dataloader is not None) != (self.val_dataloader is not None):
                raise ValueError("Cannot change validation mode when resuming training.")
            trainable = set(state["trainable"])
            for name, param in params.items():
                param.requires_grad_(name in trainable)
            if hasattr(self.model, "freeze_backbone_flag"):
                self.model.freeze_backbone_flag = not any(
                    name.startswith("model.videomae.") for name in trainable
                )
            optimizer_names = state.get("optimizer_names")
            self.history = list(state["history"])
            self.best_loss = state["best_loss"]
            self.early_stopping.best_score = state["best_score"]
            self.early_stopping.counter = state["stop_counter"]
            LOGGER.info(
                "Restored validation plateau counter: %d; early stopping %s.",
                self.early_stopping.counter,
                "enabled" if self.early_stopping.enabled else "disabled",
            )
            self.selected_score = state.get("selected_score", state["best_score"])
            self.state_machine.best_metric_value = self.selected_score
            if self.selected_score is not None and not (self.checkpoint_manager.checkpoint_dir / "best.pt").is_file():
                raise ValueError("Missing best.pt. Restore the run's original best checkpoint before resuming.")
            if "cpu_rng_state" in state:
                torch.set_rng_state(state["cpu_rng_state"].cpu())
            if self.device.type == "cuda" and state.get("cuda_rng_states"):
                torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda_rng_states"]])

        if self.optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
            if self.default_optimizer and optimizer_names is not None:
                self.optimizer.param_groups[0]["params"] = [params[name] for name in optimizer_names]
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        pending_summary = (checkpoint.get("config") or {}).get("pending_validation")
        if pending_summary is not None:
            if self.val_dataloader is None:
                raise ValueError("This checkpoint requires a validation split.")
            self.pending_validation = (epoch, MetricsSummary(**pending_summary))
            return epoch
        self.pending_validation = None
        return epoch + 1

    def _unfreeze(self) -> None:
        if not hasattr(self.model, "unfreeze_backbone"):
            return
        self.model.unfreeze_backbone()
        if self.optimizer is None:
            return
        known = {id(param) for group in self.optimizer.param_groups for param in group["params"]}
        added = [param for param in self.model.parameters() if param.requires_grad and id(param) not in known]
        if added:
            if len(self.optimizer.param_groups) != 1:
                raise ValueError("Automatic unfreezing requires a single optimizer parameter group.")
            self.optimizer.param_groups[0]["params"].extend(added)

    def _checkpoint_config(self) -> dict[str, Any]:
        params = dict(self.model.named_parameters()) if hasattr(self.model, "named_parameters") else {}
        names_by_id = {id(param): name for name, param in params.items()}
        optimizer_names = (
            [names_by_id[id(param)] for param in self.optimizer.param_groups[0]["params"]]
            if self.optimizer is not None and self.default_optimizer else None
        )
        return {"trainer": {
            "monitor_metric": self.monitor_metric,
            "dataset_fingerprint": self.dataset_fingerprint,
            "experiment": self.experiment,
            "unfreeze_epoch": self.unfreeze_epoch,
            "has_validation": self.val_dataloader is not None,
            "trainable": [name for name, param in params.items() if param.requires_grad],
            "optimizer_names": optimizer_names,
            "best_loss": self.best_loss,
            "best_score": self.early_stopping.best_score,
            "selected_score": self.selected_score,
            "stop_counter": self.early_stopping.counter,
            "early_stopping_enabled": self.early_stopping.enabled,
            "early_stopping_patience": self.early_stopping.patience,
            "history": self.history,
            "cpu_rng_state": torch.get_rng_state() if _TORCH_AVAILABLE else None,
            "cuda_rng_states": torch.cuda.get_rng_state_all()
            if _TORCH_AVAILABLE and self.device.type == "cuda" else None,
        }}

    def _optimizer_step(self, samples: int) -> None:
        # The final accumulation group may contain fewer, or unevenly sized, batches.
        params = [p for group in self.optimizer.param_groups for p in group["params"]
                  if p.grad is not None]
        for parameter in params:
            parameter.grad.div_(samples)
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()

    def _forward_batch(self, batch: dict[str, Any], labels: Any) -> dict[str, Any]:
        if "features" in batch:
            return self.model.classify_features(batch["features"].to(self.device), labels)
        return self.model(pixel_values=batch["pixel_values"].to(self.device), labels=labels)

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

        accumulated = 0
        for batch_idx, batch in enumerate(dataloader_iter, start=1):
            if not _TORCH_AVAILABLE:
                continue

            labels = batch["labels"].to(self.device)

            if self.optimizer is not None and not accumulated:
                self.optimizer.zero_grad()

            outputs = self._forward_batch(batch, labels)
            loss = outputs["loss"]
            logits = outputs["logits"]

            if loss is not None and self.optimizer is not None:
                (loss * len(labels)).backward()
                accumulated += len(labels)
                if batch_idx % self.gradient_accumulation_steps == 0:
                    self._optimizer_step(accumulated)
                    accumulated = 0

            loss_val = loss.item() if loss is not None else 0.0
            tracker.update(loss_val, logits, labels)

            if _TQDM_AVAILABLE and hasattr(dataloader_iter, "set_postfix"):
                current_summary = tracker.get_summary(include_f1=False)
                dataloader_iter.set_postfix(
                    refresh=False,
                    loss=f"{current_summary.loss:.4f}",
                    acc=f"{current_summary.accuracy:.4f}",
                )

        if accumulated:
            self._optimizer_step(accumulated)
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
                    labels = batch["labels"].to(self.device)
                    outputs = self._forward_batch(batch, labels)
                    loss_val = outputs["loss"].item() if outputs["loss"] is not None else 0.0
                    tracker.update(loss_val, outputs["logits"], labels)

                    if _TQDM_AVAILABLE and hasattr(dataloader_iter, "set_postfix"):
                        current_summary = tracker.get_summary(include_f1=False)
                        dataloader_iter.set_postfix(
                            refresh=False,
                            val_loss=f"{current_summary.loss:.4f}",
                            val_acc=f"{current_summary.accuracy:.4f}",
                        )

        return tracker.get_summary()

    def _save_ranked(self, epoch: int, metrics: dict[str, Any]) -> None:
        """Rank by strict score; patience must not hide a small improvement."""
        validation = self.val_dataloader is not None
        key = self.monitor_metric if validation else "train_loss"
        value = metrics[key]
        if not math.isfinite(value):
            raise ValueError(f"Non-finite checkpoint metric: {key}")
        if validation:
            self.early_stopping.step(value)
        direction = -1 if key in {"val_f1", "val_acc"} else 1
        rank = 1 + sum(direction * row[key] <= direction * value for row in self.history[:-1])
        if self.selected_score is not None and direction * value >= direction * self.selected_score:
            rank = max(rank, 2)
        if rank == 1:
            self.selected_score = value
            self.best_loss = metrics["val_loss" if validation else "train_loss"]
        self.state_machine.start_checkpoint(is_best=rank == 1, metric=value)
        if rank > self.save_top_k:
            return

        def filename(position: int) -> str:
            return "best.pt" if position == 1 else f"best-{position}.pt"

        directory = self.checkpoint_manager.checkpoint_dir
        for position in range(min(self.save_top_k, len(self.history)), rank, -1):
            source = directory / filename(position - 1)
            if source.is_file():
                target = directory / filename(position)
                partial = target.with_name(f".{target.name}.{uuid4().hex}.partial")
                try:
                    shutil.copyfile(source, partial)
                    partial.replace(target)
                finally:
                    partial.unlink(missing_ok=True)
        self.checkpoint_manager.save_checkpoint(
            filename(rank), self.model, self.optimizer, self.scheduler,
            epoch=epoch, metrics=metrics, extra_config=self._checkpoint_config(),
        )

    def fit(
        self, start_epoch: int = 1, *, feature_cache_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Execute full training and validation across epochs."""
        LOGGER.info("Starting VideoMAE training from epoch %d to %d on device: %s", start_epoch, self.epochs, self.device)
        if self.val_dataloader is not None:
            LOGGER.info(
                "Early stopping %s; best checkpoint selection monitors %s.",
                f"enabled (patience {self.early_stopping.patience})"
                if self.early_stopping.enabled else "disabled (run to requested epoch target)",
                self.monitor_metric,
            )
        try:
            if not 1 <= start_epoch <= self.epochs:
                raise ValueError(f"No epochs to train: --epochs must be at least {start_epoch}.")
            if self.pending_validation is not None and self.pending_validation[0] != start_epoch:
                raise ValueError("The starting epoch must match the pending validation checkpoint.")
            if feature_cache_dir is not None:
                from aura.feature_cache import cache_directory, cached_dataloader

                if self.unfreeze_epoch is not None:
                    raise ValueError("Feature caching cannot be combined with scheduled unfreezing.")
                directory = cache_directory(feature_cache_dir, self.model, self.dataset_fingerprint)
                LOGGER.info("Using frozen VideoMAE feature cache: %s", directory)
                self.train_dataloader = cached_dataloader(
                    self.train_dataloader, self.model, directory, self.device,
                )
                if self.val_dataloader is not None:
                    self.val_dataloader = cached_dataloader(
                        self.val_dataloader, self.model, directory, self.device,
                    )
            if self.unfreeze_epoch is not None and start_epoch > self.unfreeze_epoch:
                self._unfreeze()
            for epoch in range(start_epoch, self.epochs + 1):
                if self.pending_validation is None and epoch == self.unfreeze_epoch:
                    LOGGER.info("Epoch %d: Unfreezing VideoMAE backbone for fine-tuning.", epoch)
                    self._unfreeze()
                self.state_machine.begin_epoch(
                    epoch, frozen=getattr(self.model, "freeze_backbone_flag", None)
                )
                if self.pending_validation is not None:
                    _, train_summary = self.pending_validation
                    LOGGER.info("Resuming validation for epoch %d from the saved training pass.", epoch)
                else:
                    train_summary = self.train_epoch(epoch)
                    if self.val_dataloader is not None:
                        self.checkpoint_manager.save_checkpoint(
                            PENDING_VALIDATION_CHECKPOINT, self.model, self.optimizer, self.scheduler,
                            epoch=epoch,
                            extra_config={**self._checkpoint_config(),
                                          "pending_validation": asdict(train_summary)},
                        )

                if self.val_dataloader is not None:
                    self.state_machine.start_eval()
                val_summary = self.validate()

                metrics = {
                    "epoch": epoch,
                    "train_loss": train_summary.loss,
                    "train_acc": train_summary.accuracy,
                    "train_f1": train_summary.macro_f1,
                    "val_loss": val_summary.loss if self.val_dataloader is not None else None,
                    "val_acc": val_summary.accuracy if self.val_dataloader is not None else None,
                    "val_f1": val_summary.macro_f1 if self.val_dataloader is not None else None,
                }
                self.history.append(metrics)

                LOGGER.info(
                    "Epoch [%d/%d] - Train Loss: %.4f, Acc: %.4f, Macro-F1: %.4f | Val Loss: %.4f, Acc: %.4f, Macro-F1: %.4f (%.1fs)",
                    epoch,
                    self.epochs,
                    train_summary.loss,
                    train_summary.accuracy,
                    train_summary.macro_f1,
                    val_summary.loss,
                    val_summary.accuracy,
                    val_summary.macro_f1,
                    train_summary.duration_seconds,
                )

                if self.writer is not None:
                    self.writer.add_scalar("Loss/train", train_summary.loss, epoch)
                    self.writer.add_scalar("Accuracy/train", train_summary.accuracy, epoch)
                    self.writer.add_scalar("F1_Macro/train", train_summary.macro_f1, epoch)
                    if self.val_dataloader is not None:
                        self.writer.add_scalar("Loss/val", val_summary.loss, epoch)
                        self.writer.add_scalar("Accuracy/val", val_summary.accuracy, epoch)
                        self.writer.add_scalar("F1_Macro/val", val_summary.macro_f1, epoch)

                self._save_ranked(epoch, metrics)
                self.checkpoint_manager.save_checkpoint(
                    "latest.pt",
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch=epoch,
                    metrics=metrics,
                    extra_config=self._checkpoint_config(),
                )
                self.pending_validation = None
                if self.val_dataloader is not None:
                    pending_path = self.checkpoint_manager.checkpoint_dir / PENDING_VALIDATION_CHECKPOINT
                    try:
                        pending_path.unlink(missing_ok=True)
                    except OSError as error:
                        LOGGER.warning("Could not clear completed recovery checkpoint %s: %s", pending_path, error)
                if self.val_dataloader is not None and self.early_stopping.should_stop:
                    self.state_machine.trigger_early_stop(epoch=epoch, patience=self.early_stopping.patience)
                    break

            if self.state_machine.current_state != TrainingState.EARLY_STOPPED:
                self.state_machine.complete()
        except Exception as error:
            if self.state_machine.can_transition_to(TrainingState.FAILED):
                self.state_machine.fail(str(error))
            raise
        finally:
            if self.writer is not None:
                self.writer.close()

        return {
            "best_val_loss": self.best_loss if self.val_dataloader is not None else None,
            "best_train_loss": self.best_loss if self.val_dataloader is None else None,
            "history": self.history,
            "state": self.state_machine.get_snapshot(),
        }
