"""Unit tests for the AURA state machine framework."""

from __future__ import annotations

import pytest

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


def test_base_state_machine_valid_transitions() -> None:
    allowed = {
        InferenceState.UNINITIALIZED: {InferenceState.BUFFERING},
        InferenceState.BUFFERING: {InferenceState.READY, InferenceState.ERROR},
        InferenceState.READY: {InferenceState.INFERRING},
    }
    sm = BaseStateMachine(initial_state=InferenceState.UNINITIALIZED, allowed_transitions=allowed, name="TestSM")
    assert sm.current_state == InferenceState.UNINITIALIZED
    assert sm.can_transition_to(InferenceState.BUFFERING)
    assert not sm.can_transition_to(InferenceState.READY)

    sm.transition_to(InferenceState.BUFFERING, reason="starting buffer")
    assert sm.current_state == InferenceState.BUFFERING
    assert sm.previous_state == InferenceState.UNINITIALIZED


def test_base_state_machine_invalid_transition_raises() -> None:
    allowed = {
        InferenceState.UNINITIALIZED: {InferenceState.BUFFERING},
    }
    sm = BaseStateMachine(initial_state=InferenceState.UNINITIALIZED, allowed_transitions=allowed)
    with pytest.raises(InvalidStateTransitionError) as exc_info:
        sm.transition_to(InferenceState.INFERRING)

    assert "Cannot transition" in str(exc_info.value)
    assert exc_info.value.from_state == InferenceState.UNINITIALIZED
    assert exc_info.value.to_state == InferenceState.INFERRING


def test_base_state_machine_listeners_and_snapshot() -> None:
    allowed = {
        InferenceState.UNINITIALIZED: {InferenceState.BUFFERING},
        InferenceState.BUFFERING: {InferenceState.READY},
    }
    sm = BaseStateMachine(initial_state=InferenceState.UNINITIALIZED, allowed_transitions=allowed)

    events: list[tuple[InferenceState, InferenceState, dict]] = []
    sm.add_listener(lambda prev, next_st, meta: events.append((prev, next_st, meta)))

    sm.transition_to(InferenceState.BUFFERING, key="value")
    assert len(events) == 1
    assert events[0] == (InferenceState.UNINITIALIZED, InferenceState.BUFFERING, {"key": "value"})

    snapshot = sm.get_snapshot()
    assert snapshot["current_state"] == "buffering"
    assert snapshot["previous_state"] == "uninitialized"
    assert "ready" in snapshot["allowed_transitions"]
    assert snapshot["history_count"] == 1


def test_inference_state_machine_buffering_to_ready() -> None:
    ism = InferenceStateMachine(clip_length=16)
    assert ism.current_state == InferenceState.UNINITIALIZED

    # Frame 1 to 15: BUFFERING
    ism.update_buffer_count(5)
    assert ism.current_state == InferenceState.BUFFERING
    assert ism.buffered_frames == 5

    snapshot = ism.get_snapshot()
    assert snapshot["buffered_frames"] == 5
    assert snapshot["buffer_percent"] == 31.2

    # Frame 16: READY
    ism.update_buffer_count(16)
    assert ism.current_state == InferenceState.READY
    assert ism.buffered_frames == 16

    # Forward pass
    ism.start_inference()
    assert ism.current_state == InferenceState.INFERRING

    ism.finish_inference(latency=0.045)
    assert ism.current_state == InferenceState.READY
    assert ism.total_inferences == 1
    assert ism.last_latency == 0.045

    ism.stop()
    assert ism.current_state == InferenceState.STOPPED


def test_training_state_machine_lifecycle() -> None:
    tsm = TrainingStateMachine(total_epochs=5, unfreeze_epoch=3)
    assert tsm.current_state == TrainingState.IDLE

    # Epoch 1: Warmup frozen
    tsm.begin_epoch(1)
    assert tsm.current_state == TrainingState.WARMUP_FROZEN
    assert tsm.get_snapshot()["is_frozen"] is True

    # Eval pass
    tsm.start_eval()
    assert tsm.current_state == TrainingState.EVALUATING

    # Checkpoint
    tsm.start_checkpoint(is_best=True, metric=0.85)
    assert tsm.current_state == TrainingState.CHECKPOINTING
    assert tsm.best_metric_value == 0.85

    # Epoch 3: Unfrozen fine-tuning
    tsm.begin_epoch(3)
    assert tsm.current_state == TrainingState.UNFROZEN_FINE_TUNING
    assert tsm.get_snapshot()["is_frozen"] is False

    # Early stop
    tsm.start_eval()
    tsm.trigger_early_stop(epoch=3, patience=3)
    assert tsm.current_state == TrainingState.EARLY_STOPPED


def test_server_state_machine_request_lifecycle() -> None:
    ssm = ServerStateMachine()
    assert ssm.current_state == ServerState.STARTING

    ssm.set_uninitialized()
    assert ssm.current_state == ServerState.UNINITIALIZED

    ssm.set_ready("checkpoints/best.pt")
    assert ssm.current_state == ServerState.READY

    ssm.start_request()
    assert ssm.current_state == ServerState.PROCESSING
    assert ssm.active_requests == 1

    ssm.end_request(has_model=True)
    assert ssm.current_state == ServerState.READY
    assert ssm.active_requests == 0


def test_processing_status_backward_compatibility() -> None:
    assert ProcessingStatus.WRITTEN == "written"
    assert ProcessingStatus.SKIPPED == "skipped"
    assert ProcessingStatus.FAILED == "failed"
    assert ProcessingStatus.PLANNED == "planned"
    assert isinstance(ProcessingStatus.WRITTEN, str)
