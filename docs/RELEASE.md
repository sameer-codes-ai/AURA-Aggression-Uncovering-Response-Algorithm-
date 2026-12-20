# AURA source prerelease

The first prerelease is a source-only research preview. Include the source,
configuration, tests, license, and model card. Keep datasets, weights, exports,
private drafts, and annotated videos out of the release.

## Candidate scope

The [model card](../MODEL_CARD.md) records the split, checkpoint digest,
class counts and export comparison. Epoch 19 scored 51.52% test accuracy
against a 54.05% majority baseline and missed five classes entirely. Keep
predictions experimental. Exclude the INT8 export, which failed parity.

The standalone [results page](index.html) contains aggregate counts only.
Open it directly or serve that single file from a static host. Select Violence
and verify 118 of 164 clips were correct. Select Fire and verify 0 of 6.
This page performs no inference. Keep the upload and camera server local.

## Release gates

1. Commit the dataset, training, evaluation, inference, dashboard, and export
   fixes. Review the exact contents of the proposed release commit.
2. Pass the offline test suite from a clean source snapshot and require a green
   Python 3.12 CPU workflow. Check the dataset and training CLI help and the
   dashboard JavaScript syntax from the snapshot.
3. Verify checkpoint resume on the original split. Preserve the experiment's
   existing validation protocol and checkpoint selection metric.
4. Once checks are green, create a versioned research prerelease from that
   commit and link the model card. Publish the source only.

## Gates for a later model or hosted release

- Finish training and use validation macro F1 for model selection. Evaluate the
  selected checkpoint once on the separate test split. Report macro F1,
  per-class support and recall, the confusion matrix, and a majority baseline.
- Verify dataset and base-model redistribution terms before sharing artifacts.
- Benchmark the selected checkpoint and its ONNX export on representative clips.
- Treat public hosting as a separate deliverable with authentication,
  upload and retention controls, and operational testing.

## Local demo verification

Run from the checkout root with the checkpoint selected on the validation split:

```powershell
python scripts/run_dashboard.py --device cpu --threads 4 --port 0
```

The server binds to loopback. Open the URL printed by the server. It first
looks for `checkpoints/holdout/best.pt`, then for
`checkpoints/holdout-seed42-retry/best.pt`. Use `--checkpoint` and
`--metrics` to select another checkpoint and matching test report.
The source archive alone should have disabled prediction controls and a
working results link. With weights the status should show **Model Ready**.
Check a short synthetic video through Video Analysis. Look for
the final-window class and score, playable WebM annotation, and download
link. Model Analytics should display a test report only when it
matches the loaded checkpoint. A missing report is explicitly indicated.
The camera tab needs a permitted local camera; the clip API can also be
tested with synthetic JPEG frames.

Default upload limits are 64 MB, 600 frames and 1080p. Originals are removed after
processing. Annotated files stay in the ignored `outputs/web_uploads/`
directory. Keep the demo on localhost and clear generated annotations when
they are no longer needed.
