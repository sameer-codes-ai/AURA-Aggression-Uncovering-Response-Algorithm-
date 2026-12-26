# AURA repository publication checklist

Publish the reviewed Git repository as a source-only research preview.
No separate release ZIP is needed. Older local archives in `outputs/release/`
are superseded and must not be distributed. Include the source,
configuration, tests, license, and model card. Keep datasets, weights, exports,
private drafts, and annotated videos out of the release.

## Candidate scope

The [model card](../MODEL_CARD.md) records the split, checkpoint digest,
class counts and export comparison. Epoch 19 used a contaminated split.
The offline results page is a historical diagnostic only. Keep
predictions experimental. Exclude the INT8 export, which failed parity.

The standalone [results page](index.html) contains aggregate counts only.
Open it directly or serve that single file from a static host. Select Violence
and verify 118 of 164 clips were correct. Select Fire and verify 0 of 6.
This page performs no inference. Keep the upload and camera server local.

## Release gates

1. Review the proposed commit and all reachable history for private artifacts,
   credentials and restricted data. Verify ignore rules and the git remote.
2. Pass the offline test suite from a clean source snapshot and require a green
   Python 3.12 CPU workflow. Check the dataset and training CLI help and the
   dashboard JavaScript syntax from the snapshot.
3. Verify fresh training and resume on a content-verified v2 split. Keep logs,
   manifests, datasets and checkpoints out of Git. Update the model card after
   evaluation; never relabel historical numbers as clean results.
4. Obtain the repository owner's approval before pushing or changing visibility.
   Publish the reviewed source commit only. A tag is optional.

## Audit regression checks

- **01, 03, 06–08, 21, 26:** Run the data, source and split tests. Verify that
  the v2 manifest excludes duplicates, conflicting groups and unverified
  ShanghaiTech clips. Confirm all selected files still match their digests.
- **02, 09, 13:** Check the original query/value biases against the cache;
  the model tests also cover missing tensors, dropout and weighted focal loss.
- **04–05, 10–12, 14–16, 23:** Run training controls, recovery and provenance
  tests. Verify strict score ranking, class order, optimizer settings, frozen
  state and partial gradient accumulation.
- **17–20, 22, 24–25:** Run inference, visualization and web tests, including
  `node --test tests/test_dashboard_status.cjs`. Exercise a non-stride-aligned
  upload and verify that a report from another checkpoint is hidden.
- **27:** Publish from a reviewed Git revision. Ignore legacy ZIPs; do not
  attach them to a release.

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
looks for `checkpoints/clean-seed42/best.pt`, then `checkpoints/holdout/best.pt` and
`checkpoints/holdout-seed42-retry/best.pt`. Use `--checkpoint` and
`--metrics` to select another checkpoint and matching test report.
The source checkout alone should have disabled prediction controls and a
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
