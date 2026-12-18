# Keep recoverable boosting checkpoints and reject invalid cost estimates

## Operation

Install tabular extras and test dependencies. LightGBM and XGBoost alternate between two model files under the checkpoint directory. After writing the inactive file, the worker atomically replaces state.json with its slot, iteration and SHA-256. Resume checks the model digest before loading. Tests cover SIGTERM and resume with both trainers and interrupted writes.

The cloud recommender excludes invalid prices and estimates. Review the rejection reason when there is no eligible machine.

## Verification

```sh
cargo test -p tempera-cloud --lib
cd workers/python && PYTHONPATH=src python -m pytest tests/test_tabular.py -k checkpoint
```

The targeted local suites passed 25 tests.

## Recovery and scope

Use a single writer per checkpoint directory. Preserve the entire directory when uploading. Legacy snapshots remain readable. To downgrade, use an archived legacy checkpoint. Checksums detect corruption but do not authenticate files. Data distribution drift and distributed training recovery need separate validation.
