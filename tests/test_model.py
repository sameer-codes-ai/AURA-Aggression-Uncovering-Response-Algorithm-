from __future__ import annotations

from hashlib import sha256
import json

import pytest

from aura.model import AURAVideoMAEClassifier, ModelError

try:
    import torch
    import transformers
    HAS_DEPENDENCIES = True
except ImportError:
    HAS_DEPENDENCIES = False


@pytest.fixture(autouse=True)
def local_videomae(monkeypatch):
    if not HAS_DEPENDENCIES:
        return

    from transformers import VideoMAEConfig, VideoMAEForVideoClassification

    load_weights = VideoMAEForVideoClassification.from_pretrained

    def create_local(name, *, num_labels, id2label, label2id, **kwargs):
        # Keep the real Transformers loading and conversion code in this test.
        config = VideoMAEConfig(
            num_labels=num_labels, id2label=id2label, label2id=label2id,
            hidden_size=16, num_hidden_layers=2, num_attention_heads=4, intermediate_size=32,
            image_size=16, patch_size=8, num_frames=4,
            use_mean_pooling=name != "first-token",
        )
        state = VideoMAEForVideoClassification(config).state_dict()
        for layer in range(config.num_hidden_layers):
            prefix = f"videomae.encoder.layer.{layer}.attention.attention."
            if name == "native":
                state[prefix + "key.bias"].fill_(0.25)
                continue
            del state[prefix + "key.bias"]
            state[prefix + "q_bias"] = state.pop(prefix + "query.bias").fill_(layer + 1)
            state[prefix + "v_bias"] = state.pop(prefix + "value.bias").fill_(-layer - 1)
        if name == "missing":
            del state[prefix + "q_bias"]
        if name == "mismatch":
            state[prefix + "value.weight"] = torch.ones(1, 1)
        return load_weights(None, config=config, state_dict=state, **kwargs)

    monkeypatch.setattr(VideoMAEForVideoClassification, "from_pretrained", create_local)


def test_model_initialization_without_crash() -> None:
    if not HAS_DEPENDENCIES:
        with pytest.raises(ModelError):
            AURAVideoMAEClassifier(num_classes=5, freeze_backbone=True)
    else:
        model = AURAVideoMAEClassifier(num_classes=5, freeze_backbone=True)
        assert model.num_classes == 5
        assert model.freeze_backbone_flag is True


@pytest.mark.parametrize("cached", [False, True])
def test_clean_cli_training_resume_and_dashboard_report(tmp_path, monkeypatch, cached):
    """Run the real CLIs end-to-end with local, miniature VideoMAE weights."""
    from PIL import Image
    from aura.config import DatasetConfig
    from aura.web.app import AURADashboardHandler
    from scripts import evaluate, prepare_dataset, train

    config = tmp_path / "configs" / "dataset.yaml"
    config.parent.mkdir()
    config.write_text("labels: {Normal: 0, Abuse: 1}\nimage_size: 16\nclip_length: 4\n",
                      encoding="utf-8")
    for label_id, label in enumerate(("Normal", "Abuse")):
        for i in range(4):
            clip = tmp_path / "processed" / "train" / label / f"video_{label_id}_{i}"
            clip.mkdir(parents=True)
            for frame in range(4):
                Image.new("RGB", (16, 16), (120 * label_id, i, frame)).save(clip / f"{frame}.png")
            (clip / "metadata.json").write_text(json.dumps({
                "source": "fixture", "source_video_id": clip.name, "label": label,
                "label_id": label_id, "clip_length": 4, "image_size": 16,
            }), encoding="utf-8")

    manifest = tmp_path / "clean.json"
    assert prepare_dataset.main(["--config", str(config), "split", "--clean",
                                 "--manifest", str(manifest)]) == 0
    checkpoints = tmp_path / "checkpoints"
    common = ["--config", str(config), "--manifest", str(manifest), "--device", "cpu"]
    options = common + ["--checkpoint-dir", str(checkpoints), "--log-dir", str(tmp_path / "log"),
                        "--loss-type", "ce", "--class-weights", "none", "--batch-size", "1"]
    cache = tmp_path / "features"
    if cached:
        options += ["--cache-features", str(cache)]
    assert train.main(options + ["--epochs", "1"]) == 0
    with monkeypatch.context() as patch:
        if cached:
            from aura.dataset import AURAVideoDataset

            entries = list(cache.rglob("*.npz"))
            assert len(entries) == 6
            assert {entry.stem.split("-")[0] for entry in entries} == {"train", "val"}

            def unexpected(*args):
                pytest.fail("A warm cache must skip both decoding and encoding.")

            patch.setattr(AURAVideoDataset, "_load_frames", unexpected)
            patch.setattr(AURAVideoMAEClassifier, "extract_features", unexpected)
        resume = options + ["--epochs", "2", "--resume", str(checkpoints / "latest.pt")]
        assert train.main(resume) == 0
    best = checkpoints / "best.pt"
    assert evaluate.main(common + ["--checkpoint", str(best), "--split", "test",
                                   "--output-dir", str(tmp_path)]) == 0

    handler = AURADashboardHandler.__new__(AURADashboardHandler)
    handler.dataset_config = DatasetConfig.load(config)
    handler.checkpoint_path = best
    handler.metrics_path = tmp_path / "metrics.json"
    handler.inference_engine = object()
    record = torch.load(best, weights_only=True)
    handler.checkpoint_epoch = record["epoch"]
    handler.checkpoint_sha256 = sha256(best.read_bytes()).hexdigest()
    handler.dataset_fingerprint = record["config"]["trainer"]["dataset_fingerprint"]
    assert handler._evaluation_report()["total_samples"] == 2
    handler.checkpoint_sha256 = "0" * 64
    assert "message" in handler._evaluation_report()


@pytest.mark.parametrize("name", ["native", "first-token"])
def test_cached_head_matches_logits_loss_dropout_and_gradients(name):
    model = AURAVideoMAEClassifier(
        pretrained_model_name_or_path=name, num_classes=3, dropout_rate=0.3, loss_type="focal",
    )
    pixels = torch.randn(2, 4, 3, 16, 16)
    labels = torch.tensor([1, 0])
    model.eval()
    features = model.extract_features(pixels)
    assert features.shape == (2, 16)
    assert not features.requires_grad
    torch.testing.assert_close(
        model(pixels)["logits"], model.classify_features(features, labels)["logits"],
    )

    model.train()
    torch.manual_seed(7)
    direct = model(pixels, labels)
    direct["loss"].backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    model.zero_grad()
    torch.manual_seed(7)
    cached = model.classify_features(features, labels)
    torch.testing.assert_close(cached["logits"], direct["logits"])
    torch.testing.assert_close(cached["loss"], direct["loss"])
    cached["loss"].backward()
    for n, p in model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p.grad, grads[n])
        else:
            assert p.grad is None


def test_cache_depends_on_split_and_frozen_encoder_only(tmp_path):
    from aura.feature_cache import cache_directory

    model = AURAVideoMAEClassifier()
    directory = cache_directory(tmp_path, model, "split-a")
    assert cache_directory(tmp_path, model, "split-b") != directory
    with torch.no_grad():
        model.model.classifier.weight.add_(1)
        model.model.fc_norm.weight.add_(1)
        assert cache_directory(tmp_path, model, "split-a") == directory
        next(model.model.videomae.parameters()).add_(1)
        assert cache_directory(tmp_path, model, "split-a") != directory
    model.unfreeze_backbone()
    with pytest.raises(ValueError, match="fully frozen"):
        cache_directory(tmp_path, model, "split-a")


def test_partial_feature_cache_recovers_without_resampling(tmp_path, monkeypatch):
    from PIL import Image

    from aura.dataset import AURAVideoDataset, create_dataloader
    from aura.feature_cache import cache_directory, cached_dataloader

    for i in range(3):
        clip = tmp_path / "train" / f"clip-{i}"
        clip.mkdir(parents=True)
        (clip / "metadata.json").write_text(json.dumps({"label": "A" if i else "B"}))
        for frame in range(4):
            Image.new("RGB", (16, 16), (i, frame, 0)).save(clip / f"{frame}.png")

    dataset = AURAVideoDataset(tmp_path, split="train")
    loader = create_dataloader(dataset, batch_size=2, balanced_sampling=True)
    model = AURAVideoMAEClassifier(num_classes=2)
    directory = cache_directory(tmp_path, model, "split")
    rng_state = torch.get_rng_state()
    cold = cached_dataloader(loader, model, directory, torch.device("cpu"))
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert cold.batch_sampler is loader.batch_sampler
    (directory / "train-1.npz").write_bytes(b"truncated")
    (directory / "train-2.npz").unlink()
    decoded = []
    load_frames = dataset._load_frames

    def record(paths):
        decoded.append(paths[0].parent.name)
        return load_frames(paths)

    monkeypatch.setattr(dataset, "_load_frames", record)
    rebuilt = cached_dataloader(loader, model, directory, torch.device("cpu"))
    assert decoded == ["clip-1", "clip-2"]
    torch.testing.assert_close(cold.dataset, rebuilt.dataset)
    assert [len(batch["labels"]) for batch in rebuilt] == [2, 1]


def test_caching_rejects_unfreeze_epoch(caplog):
    from scripts import train

    assert train.main(["--cache-features", "--unfreeze-epoch", "2"]) == 2
    assert "without --unfreeze-epoch" in caplog.text


def test_model_freezing_and_unfreezing_logic() -> None:
    if not HAS_DEPENDENCIES:
        pytest.skip("PyTorch or Transformers not installed in current environment.")

    model = AURAVideoMAEClassifier(num_classes=3, freeze_backbone=True)
    trainable, total = model.get_trainable_parameters_count()
    assert trainable < total

    model.unfreeze_backbone()
    trainable_after, total_after = model.get_trainable_parameters_count()
    assert trainable_after == total_after

    model.freeze_backbone()
    trainable_frozen, _ = model.get_trainable_parameters_count()
    assert trainable_frozen < total_after


@pytest.mark.skipif(not HAS_DEPENDENCIES, reason="VideoMAE dependencies unavailable")
def test_videomae_matches_saved_attention_layout() -> None:
    """The epoch-19 state dict contains separate query, key and value biases."""
    model = AURAVideoMAEClassifier(num_classes=12)
    keys = model.model.state_dict()
    for layer in range(2):
        prefix = f"videomae.encoder.layer.{layer}.attention.attention."
        assert (keys[prefix + "query.bias"] == layer + 1).all()
        assert (keys[prefix + "value.bias"] == -layer - 1).all()
        assert (keys[prefix + "key.bias"] == 0).all()


@pytest.mark.skipif(not HAS_DEPENDENCIES, reason="PyTorch or Transformers not installed")
@pytest.mark.parametrize("name", ["missing", "mismatch"])
def test_partial_encoder_cannot_be_frozen(name) -> None:
    with pytest.raises(ModelError, match="Incompatible VideoMAE backbone"):
        AURAVideoMAEClassifier(pretrained_model_name_or_path=name)


@pytest.mark.skipif(not HAS_DEPENDENCIES, reason="PyTorch or Transformers not installed")
def test_native_bias_and_checkpoint_keys_survive_dropout() -> None:
    model = AURAVideoMAEClassifier(pretrained_model_name_or_path="native", dropout_rate=1.0)
    classifier = model.model.classifier
    assert (model.model.videomae.encoder.layer[0].attention.attention.key.bias == 0.25).all()
    assert set(classifier.state_dict()) == {"weight", "bias"}
    features = torch.ones(2, classifier.in_features)
    model.train()
    assert torch.equal(classifier(features), classifier.bias.expand(2, -1))
    model.eval()
    expected = torch.nn.functional.linear(features, classifier.weight, classifier.bias)
    assert torch.equal(classifier(features), expected)


@pytest.mark.skipif(not HAS_DEPENDENCIES, reason="PyTorch or Transformers not installed")
@pytest.mark.parametrize("smoothing", [0.0, 0.2])
def test_focal_probability_excludes_weights_and_smoothing(smoothing) -> None:
    model = AURAVideoMAEClassifier(
        num_classes=2, class_weights=[2.0, 1.0], loss_type="focal",
        label_smoothing=smoothing, focal_gamma=2.0,
    )
    logits = torch.tensor([[0.0, 0.0], [0.0, 1.0]], requires_grad=True)
    labels = torch.tensor([0, 1])
    ce = torch.nn.functional.cross_entropy(
        logits, labels, weight=model.class_weights_tensor,
        reduction="none", label_smoothing=smoothing,
    )
    p_true = torch.tensor([0.5, torch.sigmoid(torch.tensor(1.0)).item()])
    loss = model.compute_loss(logits, labels)
    torch.testing.assert_close(loss, ((1 - p_true).square() * ce).mean())
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_model_loss_computation_weighted_and_focal() -> None:
    if not HAS_DEPENDENCIES:
        pytest.skip("PyTorch or Transformers not installed in current environment.")

    model = AURAVideoMAEClassifier(
        num_classes=3,
        class_weights=[1.0, 2.0, 5.0],
        loss_type="weighted_ce",
    )
    assert model.class_weights_tensor is not None
    assert model.class_weights_tensor.shape == (3,)

    logits = torch.tensor([[2.0, 0.5, 0.1], [0.1, 1.5, 0.2]])
    labels = torch.tensor([0, 2])
    loss = model.compute_loss(logits, labels)
    assert loss.item() > 0.0

    # Test focal loss mode
    model_focal = AURAVideoMAEClassifier(
        num_classes=3,
        loss_type="focal",
        focal_gamma=2.0,
    )
    focal_loss = model_focal.compute_loss(logits, labels)
    assert focal_loss.item() > 0.0
