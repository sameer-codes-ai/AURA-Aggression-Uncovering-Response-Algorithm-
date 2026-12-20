# AURA source prerelease

The first prerelease is a source-only research preview. Include the source,
configuration, tests, license, and model card. Keep datasets, weights, exports,
private drafts, and annotated videos out of the release.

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
