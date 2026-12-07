"""AURA reusable components for video aggression detection."""

from aura.dataset import AURAVideoDataset, DatasetLoadError, collate_video_clips, create_dataloader
from aura.evaluation import EvaluationMetrics, Evaluator, compute_metrics, save_evaluation_report
from aura.inference import InferenceEngine, PredictionResult
from aura.model import AURAVideoMAEClassifier, ModelError
from aura.optimization import ONNXInferenceSession, OptimizationError, export_to_onnx, quantize_onnx_model
from aura.state import (
    BaseStateMachine,
    InferenceState,
    InferenceStateMachine,
    InvalidStateTransitionError,
    OptimizationState,
    ProcessingStatus,
    ServerState,
    ServerStateMachine,
    TrainingState,
    TrainingStateMachine,
    VideoUploadState,
)
from aura.training import CheckpointManager, EarlyStopping, MetricsTracker, Trainer
from aura.visualization import AttentionVisualizer, export_publication_figures, plot_roc_pr_curves, plot_training_history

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
    "AttentionVisualizer",
    "plot_training_history",
    "plot_roc_pr_curves",
    "export_publication_figures",
    "export_to_onnx",
    "quantize_onnx_model",
    "ONNXInferenceSession",
    "OptimizationError",
    "BaseStateMachine",
    "InvalidStateTransitionError",
    "InferenceState",
    "InferenceStateMachine",
    "TrainingState",
    "TrainingStateMachine",
    "ServerState",
    "ServerStateMachine",
    "VideoUploadState",
    "ProcessingStatus",
    "OptimizationState",
]