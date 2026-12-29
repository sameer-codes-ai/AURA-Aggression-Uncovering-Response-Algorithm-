# AURA source prerelease

Use the [repository publication checklist](docs/RELEASE.md) for the current
workflow. The Git revision is the release source. Do not upload a separate
ZIP, the private v2 manifest, training data, checkpoints or historical archives.

The first prerelease is a source-only research preview. Include the source,
configuration, tests, license, and model card. Keep datasets, weights, exports,
private drafts, and annotated videos out of the release.

## Release gates

1. Commit the dataset, training, evaluation, inference, dashboard, and export
   fixes. Review the exact contents of the proposed release commit.
2. Pass the offline test suite from a clean source snapshot and require a green
   Python 3.12 CPU workflow. Check the dataset and training CLI help and the
   dashboard JavaScript syntax from the snapshot.
3. Confirm content verification, feature cache reuse and training recovery on
   the v2 manifest. Keep the epoch-19 historical report labeled as contaminated.
4. Review repository history and confirm owner approval before pushing
   or changing visibility. Link the model card. Publish the source only.

## Gates for a later model or hosted release

- Use validation macro F1 for model selection. Confirm performance on separately
  collected data after tuning informed by the v2 test audit. Report macro F1,
  per-class support and recall, the confusion matrix and a majority baseline.
- Verify dataset and base-model redistribution terms before sharing artifacts.
- Benchmark the selected checkpoint and its ONNX export on representative clips.
- Treat public hosting as a separate deliverable with authentication,
  upload and retention controls, and operational testing.
