"""AURA reusable components for video aggression detection."""

from aura.dataset import AURAVideoDataset, DatasetLoadError, collate_video_clips, create_dataloader
from aura.evaluation import EvaluationMetrics, Evaluator, compute_metrics, save_evaluation_report
from aura.inference import InferenceEngine, PredictionResult
from aura.model import AURAVideoMAEClassifier, ModelError
from aura.training import CheckpointManager, EarlyStopping, MetricsTracker, Trainer

__version__ = "0.1.0"

__all__ = [
    "AURAVideoDataset",
    "DatasetLoadError",
    "collate_video_clips",
    "create_dataloader",
    "AURAVideoMAEClassifier",
    "ModelError",
    "CheckpointManager",
    "EarlyStopping",
    "MetricsTracker",
    "Trainer",
    "EvaluationMetrics",
    "Evaluator",
    "compute_metrics",
    "save_evaluation_report",
    "InferenceEngine",
    "PredictionResult",
]