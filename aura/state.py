"""Explicit, typed state machine framework for AURA.

Elevates:
- UX: Deterministic state indicators, granular progress reporting, and recovery cues.
- DX: Strict type safety, explicit transition tables, inspection snapshots, and lifecycle hooks.
- AX: Structured, introspectable JSON state snapshots with allowed next transitions and diagnostic telemetry.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import logging
import time
from typing import Any, Callable, Generic, TypeVar

LOGGER = logging.getLogger(__name__)


class InvalidStateTransitionError(RuntimeError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, from_state: Any, to_state: Any, allowed_states: set[Any]) -> None:
        self.from_state = from_state
        self.to_state = to_state
        self.allowed_states = allowed_states
        allowed_repr = ", ".join(repr(s.value if hasattr(s, "value") else str(s)) for s in allowed_states)
        super().__init__(
            f"Cannot transition from {from_state} to {to_state}. "
            f"Allowed target transitions from {from_state}: [{allowed_repr}]"
        )


# =====================================================================
# State Enumerations (Subclasses of str & Enum for 100% backward compatibility)
# =====================================================================


class InferenceState(str, Enum):
    """Lifecycle states of the real-time sliding-window inference pipeline."""

    UNINITIALIZED = "uninitialized"  # Model or engine instantiated, pipeline not primed
    BUFFERING = "buffering"          # Accumulating video frames into ring buffer (< clip_length)
    READY = "ready"                  # Buffer is full (len == clip_length), ready for evaluation
    INFERRING = "inferring"          # Actively computing forward pass on clip tensor
    STOPPED = "stopped"              # Stream or video processing cleanly terminated
    ERROR = "error"                  # Encountered an unrecoverable failure during processing


class TrainingState(str, Enum):
    """Lifecycle states of the VideoMAE training and validation orchestrator."""

    IDLE = "idle"                                   # Trainer created, dataloaders bound, ready to train
    WARMUP_FROZEN = "warmup_frozen"                 # Training epochs with frozen VideoMAE backbone
    UNFROZEN_FINE_TUNING = "unfrozen_fine_tuning"   # Backbone unfrozen for end-to-end gradient updates
    EVALUATING = "evaluating"                       # Running validation dataset evaluation pass
    CHECKPOINTING = "checkpointing"                 # Saving model weights (best.pt / latest.pt)
    EARLY_STOPPED = "early_stopped"                 # Halting early due to metric stagnation
    COMPLETED = "completed"                         # All requested epochs executed successfully
    FAILED = "failed"                               # Aborted due to exception


class ServerState(str, Enum):
    """Lifecycle states of the AURA HTTP dashboard server."""

    STARTING = "starting"            # Server bootstrapping and binding socket
    UNINITIALIZED = "uninitialized"  # Running online, but without a loaded model checkpoint
    READY = "ready"                  # Model weights loaded, ready for inference requests
    PROCESSING = "processing"        # Actively executing an inference or upload task
    STOPPED = "stopped"              # Server gracefully shut down
    ERROR = "error"                  # Critical server error encountered


class VideoUploadState(str, Enum):
    """Lifecycle states of an asynchronous video file upload and processing job."""

    IDLE = "idle"              # No file uploaded
    UPLOADING = "uploading"    # Receiving multipart file payload
    PROCESSING = "processing"  # Extracting frames and running sliding window inference
    COMPLETED = "completed"    # Annotation finished, output video and classification ready
    FAILED = "failed"          # Upload failed or model inference errored


class ProcessingStatus(str, Enum):
    """Lifecycle states of individual clip extraction in dataset preprocessing."""

    PLANNED = "planned"
    SKIPPED = "skipped"
    WRITTEN = "written"
    FAILED = "failed"


class OptimizationState(str, Enum):
    """Lifecycle states of the ONNX export and INT8 quantization pipeline."""

    IDLE = "idle"
    EXPORTING_ONNX = "exporting_onnx"
    ONNX_EXPORTED = "onnx_exported"
    QUANTIZING_INT8 = "quantizing_int8"
    QUANTIZED = "quantized"
    BENCHMARKING = "benchmarking"
    COMPLETED = "completed"
    FAILED = "failed"


# =====================================================================
# State Machine Primitives
# =====================================================================

TState = TypeVar("TState", bound=Enum)


@dataclass(frozen=True)
class StateTransitionRecord:
    """Historical audit log entry of a state transition."""

    from_state: str
    to_state: str
    timestamp: float
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseStateMachine(Generic[TState]):
    """Generic, observable, typed finite state machine."""

    def __init__(
        self,
        initial_state: TState,
        allowed_transitions: dict[TState, set[TState]],
        name: str = "StateMachine",
        max_history: int = 50,
    ) -> None:
        self.name = name
        self._current_state: TState = initial_state
        self._previous_state: TState | None = None
        self._allowed_transitions: dict[TState, set[TState]] = allowed_transitions
        self._listeners: list[Callable[[TState, TState, dict[str, Any]], None]] = []
        self._history: list[StateTransitionRecord] = []
        self._max_history = max_history
        self._last_transition_time = time.time()

    @property
    def current_state(self) -> TState:
        """Return the current active state."""
        return self._current_state

    @property
    def state(self) -> TState:
        """Alias for current_state."""
        return self._current_state

    @property
    def previous_state(self) -> TState | None:
        """Return the previous state before the most recent transition."""
        return self._previous_state

    @property
    def allowed_next_states(self) -> set[TState]:
        """Return the set of valid next states reachable from current state."""
        return self._allowed_transitions.get(self._current_state, set())

    def can_transition_to(self, target_state: TState) -> bool:
        """Check whether transitioning to `target_state` is legal."""
        return target_state in self.allowed_next_states

    def transition_to(self, target_state: TState, **metadata: Any) -> TState:
        """Attempt to transition to target_state.

        Raises:
            InvalidStateTransitionError: If target_state is not in allowed_next_states.
        """
        if not self.can_transition_to(target_state):
            raise InvalidStateTransitionError(self._current_state, target_state, self.allowed_next_states)

        prev = self._current_state
        now = time.time()
        self._previous_state = prev
        self._current_state = target_state
        self._last_transition_time = now

        record = StateTransitionRecord(
            from_state=str(prev.value if hasattr(prev, "value") else prev),
            to_state=str(target_state.value if hasattr(target_state, "value") else target_state),
            timestamp=now,
            metadata=metadata,
        )
        self._history.append(record)
        if len(self._history) > self._max_history:
            self._history.pop(0)

        # Notify observers
        for listener in self._listeners:
            try:
                listener(prev, target_state, metadata)
            except Exception as err:
                LOGGER.warning("Error in state machine listener: %s", err)

        LOGGER.debug("[%s] Transitioned %s -> %s (metadata=%s)", self.name, prev, target_state, metadata)
        return self._current_state

    def add_listener(self, listener: Callable[[TState, TState, dict[str, Any]], None]) -> None:
        """Register a callback for state transition notifications."""
        self._listeners.append(listener)

    def get_snapshot(self) -> dict[str, Any]:
        """Return a structured, JSON-serializable snapshot of current state for agents and UI."""
        return {
            "name": self.name,
            "current_state": self._current_state.value if hasattr(self._current_state, "value") else str(self._current_state),
            "previous_state": self._previous_state.value if (self._previous_state and hasattr(self._previous_state, "value")) else (str(self._previous_state) if self._previous_state else None),
            "allowed_transitions": [s.value if hasattr(s, "value") else str(s) for s in sorted(self.allowed_next_states, key=lambda s: str(s))],
            "last_transition_time": self._last_transition_time,
            "history_count": len(self._history),
            "recent_transitions": [
                {
                    "from": r.from_state,
                    "to": r.to_state,
                    "timestamp": r.timestamp,
                    "metadata": r.metadata,
                }
                for r in self._history[-5:]
            ],
        }


# =====================================================================
# Specialized Domain State Machines
# =====================================================================


class InferenceStateMachine(BaseStateMachine[InferenceState]):
    """Manages sliding window inference states and ring-buffer fullness."""

    ALLOWED_TRANSITIONS: dict[InferenceState, set[InferenceState]] = {
        InferenceState.UNINITIALIZED: {InferenceState.BUFFERING, InferenceState.READY, InferenceState.ERROR},
        InferenceState.BUFFERING: {InferenceState.BUFFERING, InferenceState.READY, InferenceState.ERROR, InferenceState.STOPPED},
        InferenceState.READY: {InferenceState.INFERRING, InferenceState.BUFFERING, InferenceState.ERROR, InferenceState.STOPPED},
        InferenceState.INFERRING: {InferenceState.READY, InferenceState.BUFFERING, InferenceState.ERROR, InferenceState.STOPPED},
        InferenceState.STOPPED: {InferenceState.BUFFERING, InferenceState.UNINITIALIZED, InferenceState.READY},
        InferenceState.ERROR: {InferenceState.UNINITIALIZED, InferenceState.BUFFERING, InferenceState.STOPPED},
    }

    def __init__(self, clip_length: int = 16) -> None:
        super().__init__(
            initial_state=InferenceState.UNINITIALIZED,
            allowed_transitions=self.ALLOWED_TRANSITIONS,
            name="InferenceEngine",
        )
        self.clip_length = clip_length
        self.buffered_frames = 0
        self.total_inferences = 0
        self.last_latency = 0.0

    def update_buffer_count(self, count: int) -> InferenceState:
        """Update buffer count and trigger appropriate state transition."""
        self.buffered_frames = min(count, self.clip_length)
        if self.buffered_frames < self.clip_length:
            if self.current_state != InferenceState.BUFFERING:
                self.transition_to(InferenceState.BUFFERING, buffered=self.buffered_frames, capacity=self.clip_length)
        else:
            if self.current_state in {InferenceState.BUFFERING, InferenceState.UNINITIALIZED, InferenceState.STOPPED}:
                self.transition_to(InferenceState.READY, buffered=self.buffered_frames, capacity=self.clip_length)
        return self.current_state

    def start_inference(self) -> None:
        """Mark start of forward pass calculation."""
        if self.current_state == InferenceState.READY:
            self.transition_to(InferenceState.INFERRING)

    def finish_inference(self, latency: float) -> None:
        """Mark completion of forward pass calculation."""
        self.total_inferences += 1
        self.last_latency = latency
        if self.current_state == InferenceState.INFERRING:
            self.transition_to(InferenceState.READY, latency=latency, total_inferences=self.total_inferences)

    def stop(self) -> None:
        """Mark pipeline as cleanly stopped."""
        if self.can_transition_to(InferenceState.STOPPED):
            self.transition_to(InferenceState.STOPPED)

    def fail(self, reason: str) -> None:
        """Mark pipeline as errored."""
        if self.can_transition_to(InferenceState.ERROR):
            self.transition_to(InferenceState.ERROR, reason=reason)

    def get_snapshot(self) -> dict[str, Any]:
        snapshot = super().get_snapshot()
        snapshot.update({
            "clip_length": self.clip_length,
            "buffered_frames": self.buffered_frames,
            "buffer_percent": round((self.buffered_frames / max(1, self.clip_length)) * 100.0, 1),
            "total_inferences": self.total_inferences,
            "last_latency_ms": round(self.last_latency * 1000.0, 2),
        })
        return snapshot


class TrainingStateMachine(BaseStateMachine[TrainingState]):
    """Manages training lifecycles across epochs, warmup, validation, and early stopping."""

    ALLOWED_TRANSITIONS: dict[TrainingState, set[TrainingState]] = {
        TrainingState.IDLE: {TrainingState.WARMUP_FROZEN, TrainingState.UNFROZEN_FINE_TUNING, TrainingState.FAILED},
        TrainingState.WARMUP_FROZEN: {
            TrainingState.EVALUATING,
            TrainingState.UNFROZEN_FINE_TUNING,
            TrainingState.CHECKPOINTING,
            TrainingState.FAILED,
        },
        TrainingState.UNFROZEN_FINE_TUNING: {
            TrainingState.EVALUATING,
            TrainingState.CHECKPOINTING,
            TrainingState.FAILED,
        },
        TrainingState.EVALUATING: {
            TrainingState.CHECKPOINTING,
            TrainingState.EARLY_STOPPED,
            TrainingState.COMPLETED,
            TrainingState.WARMUP_FROZEN,
            TrainingState.UNFROZEN_FINE_TUNING,
            TrainingState.FAILED,
        },
        TrainingState.CHECKPOINTING: {
            TrainingState.WARMUP_FROZEN,
            TrainingState.UNFROZEN_FINE_TUNING,
            TrainingState.EARLY_STOPPED,
            TrainingState.COMPLETED,
            TrainingState.FAILED,
        },
        TrainingState.EARLY_STOPPED: {TrainingState.IDLE},
        TrainingState.COMPLETED: {TrainingState.IDLE},
        TrainingState.FAILED: {TrainingState.IDLE},
    }

    def __init__(self, total_epochs: int, unfreeze_epoch: int | None = None,
                 initially_frozen: bool | None = None) -> None:
        super().__init__(
            initial_state=TrainingState.IDLE,
            allowed_transitions=self.ALLOWED_TRANSITIONS,
            name="Trainer",
        )
        self.total_epochs = total_epochs
        self.unfreeze_epoch = unfreeze_epoch
        self.initially_frozen = initially_frozen if initially_frozen is not None else (
            unfreeze_epoch is not None and unfreeze_epoch > 1
        )
        self.is_frozen = self.initially_frozen
        self.current_epoch = 0
        self.best_metric_value: float | None = None

    def begin_epoch(self, epoch: int, *, frozen: bool | None = None) -> TrainingState:
        """Determine whether current epoch is frozen warmup or unfrozen fine-tuning."""
        self.current_epoch = epoch
        is_frozen = frozen if frozen is not None else (
            self.initially_frozen and (self.unfreeze_epoch is None or epoch < self.unfreeze_epoch)
        )
        self.is_frozen = is_frozen
        target = TrainingState.WARMUP_FROZEN if is_frozen else TrainingState.UNFROZEN_FINE_TUNING
        return self.transition_to(target, epoch=epoch, is_frozen=is_frozen)

    def start_eval(self) -> TrainingState:
        """Transition into evaluation state."""
        return self.transition_to(TrainingState.EVALUATING, epoch=self.current_epoch)

    def start_checkpoint(self, is_best: bool, metric: float) -> TrainingState:
        """Transition into checkpoint saving state."""
        if is_best:
            self.best_metric_value = metric
        return self.transition_to(TrainingState.CHECKPOINTING, is_best=is_best, metric=metric)

    def trigger_early_stop(self, epoch: int, patience: int) -> TrainingState:
        """Mark early stopping triggered."""
        return self.transition_to(TrainingState.EARLY_STOPPED, epoch=epoch, patience=patience)

    def complete(self) -> TrainingState:
        """Mark entire training schedule completed."""
        return self.transition_to(TrainingState.COMPLETED, final_epoch=self.current_epoch)

    def fail(self, error: str) -> TrainingState:
        """Mark training run as failed."""
        return self.transition_to(TrainingState.FAILED, error=error)

    def get_snapshot(self) -> dict[str, Any]:
        snapshot = super().get_snapshot()
        snapshot.update({
            "current_epoch": self.current_epoch,
            "total_epochs": self.total_epochs,
            "unfreeze_epoch": self.unfreeze_epoch,
            "best_metric_value": self.best_metric_value,
            "is_frozen": self.is_frozen,
        })
        return snapshot


class ServerStateMachine(BaseStateMachine[ServerState]):
    """Manages AURA Web Dashboard server states."""

    ALLOWED_TRANSITIONS: dict[ServerState, set[ServerState]] = {
        ServerState.STARTING: {ServerState.UNINITIALIZED, ServerState.READY, ServerState.ERROR},
        ServerState.UNINITIALIZED: {ServerState.READY, ServerState.PROCESSING, ServerState.STOPPED, ServerState.ERROR},
        ServerState.READY: {ServerState.PROCESSING, ServerState.STOPPED, ServerState.ERROR, ServerState.UNINITIALIZED},
        ServerState.PROCESSING: {ServerState.READY, ServerState.UNINITIALIZED, ServerState.ERROR, ServerState.STOPPED},
        ServerState.STOPPED: {ServerState.STARTING, ServerState.UNINITIALIZED},
        ServerState.ERROR: {ServerState.STARTING, ServerState.STOPPED},
    }

    def __init__(self) -> None:
        super().__init__(
            initial_state=ServerState.STARTING,
            allowed_transitions=self.ALLOWED_TRANSITIONS,
            name="DashboardServer",
        )
        self.active_requests = 0

    def set_ready(self, checkpoint: str | None = None) -> None:
        self.transition_to(ServerState.READY, checkpoint=checkpoint)

    def set_uninitialized(self) -> None:
        self.transition_to(ServerState.UNINITIALIZED)

    def start_request(self) -> None:
        self.active_requests += 1
        if self.current_state in {ServerState.READY, ServerState.UNINITIALIZED}:
            self.transition_to(ServerState.PROCESSING, active_requests=self.active_requests)

    def end_request(self, has_model: bool = True) -> None:
        self.active_requests = max(0, self.active_requests - 1)
        if self.active_requests == 0 and self.current_state == ServerState.PROCESSING:
            target = ServerState.READY if has_model else ServerState.UNINITIALIZED
            self.transition_to(target, active_requests=0)

    def stop(self) -> None:
        if self.can_transition_to(ServerState.STOPPED):
            self.transition_to(ServerState.STOPPED)

    def get_snapshot(self) -> dict[str, Any]:
        snapshot = super().get_snapshot()
        snapshot.update({
            "active_requests": self.active_requests,
        })
        return snapshot
