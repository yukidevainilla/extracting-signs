# Validation

The recorded checks cover software execution and compatibility with the original MIL code. Recognition accuracy on a new corpus still requires an annotated evaluation set.

## MIL and data preparation

- 14 software tests passed, covering the MIL model, embedding adapters, subtitle parsing and configuration.
- Predictions on 24 consecutive LSF word occurrences matched the original exporter in candidate rank, key, score and timestamp: 72 rows at top-3.
- CPU and GPU predictions selected the same candidates. The largest score difference was `1.7881393432617188e-07`.
- Training completed two steps on real-data bags as an execution check.

The detailed record is [VALIDATION.json](VALIDATION.json). The 24 occurrences were a compatibility sample rather than a random accuracy sample.

## Video pipeline

A 4.6-second, 25 fps test video was made by repeating a short signing clip and adding invented French subtitles. Pose extraction, segmentation, embeddings and prediction completed, producing 10 candidates, five word occurrences and 15 top-3 rows. Two exported review clips were decoded successfully.

Resume reused completed output and rejected a changed configuration. Runtime versions and results are in [RAW_VIDEO_VALIDATION.json](RAW_VIDEO_VALIDATION.json). The video and invented text test the connections between stages; they provide no sign-label accuracy measurement.

## Differences from the earlier experiments

The package trainer uses float32, a streaming shuffle buffer, no clip cap, and a final checkpoint. The original scripts also used mixed precision, early stopping and a composite checkpoint selection rule.

The video pipeline uses OpenCV decoding and float32 visual inference. The available original extractor uses Decord and CUDA autocast and is configured for LSM. The exact LSF extraction settings and the checkpoint used for the earlier exported clips remain unconfirmed.

## Checks still needed

- A fresh installation using the documented environment recipes. The completed runs used existing environments.
- Full WhisperX transcription and alignment with speech models.
- spaCy filtering through the complete video pipeline.
- Refinement, large-corpus processing, training convergence and held-out checkpoint selection.

Use a small annotated set from the target recordings to assess candidate quality, subtitle timing and any score threshold before processing the full corpus.
