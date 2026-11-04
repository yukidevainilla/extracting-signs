# Validation

The annotation pipeline was checked on 29 October 2026. The tests cover software execution, input/output handling and compatibility with the original MIL code. Accuracy on new recordings requires a separate annotated evaluation set.

## Installation

The main and pose dependencies were installed into new Python 3.10 virtual environments on Windows, without inherited system packages. Both passed `pip check`. The main environment used torch 2.8.0+cpu and torchvision 0.23.0+cpu; the pose environment used torch 2.4.1, MediaPipe 0.10.11 and pose-format 0.9.0.

The tested dependency sets and installation commands are in [environments/README.md](../environments/README.md). Pretrained weights and an existing CamemBERT snapshot were supplied as model inputs.

## Automated checks

37 tests; the refinement tests that need the reference scripts' plotting dependencies are skipped when those are absent. They cover the MIL loss, masks, checkpoint loading, preparation and prediction, HDF5 joins, subtitle parsing, configuration, cache validation and failed-output handling. Regression cases include dotted video IDs, combining accents, VTT comments, non-finite weights, modified cached embeddings and predictions outside the source video.

Predictions on 24 consecutive LSF word occurrences matched the original exporter exactly in candidate key, rank, score and timestamp: 72 rows at top-3. The comparison was repeated in the new CPU environment.

## Video pipeline

The full pipeline ran in the new environments on a 4.6-second, 25 fps test video, made by repeating a short signing clip and adding invented subtitle text. It produced 10 candidates, five word occurrences and 15 top-3 prediction rows. Two exported review clips were decoded successfully.

A completed run resumed without regenerating poses. A modified cached embedding was rejected. A damaged bag file was archived and rebuilt from the verified embeddings; the resulting predictions matched the first run exactly.

The detailed results are in [AUDIT_VALIDATION.json](AUDIT_VALIDATION.json). Earlier CPU/GPU checks are retained in [VALIDATION.json](VALIDATION.json) and [RAW_VIDEO_VALIDATION.json](RAW_VIDEO_VALIDATION.json). The invented subtitles make this a software test, not a sign-label accuracy measurement.

## Rebuilt BOBSL backbone

The new converter was executed on the identified 704 MB Oxford checkpoint. All 351 retained tensors matched the recovered cleaned file exactly. The complete video pipeline was then run again with the regenerated backbone, including pose extraction and clip export. Its predictions CSV matched the earlier run byte for byte; both exported review clips decoded successfully. Source hashes and results are in [BOBSL_VALIDATION.json](BOBSL_VALIDATION.json).

## Remaining limits

- The exact visual extraction settings and checkpoint used for the earlier exported LSF clips remain unconfirmed.
- The current visual encoder uses OpenCV decoding and float32 inference. The available original extractor uses Decord and CUDA autocast and is configured for LSM.
- Full WhisperX transcription, spaCy filtering through the complete video pipeline, refinement and large-corpus processing have not been validated here.
- Training convergence, held-out checkpoint selection and performance on new language pairs remain to be evaluated.

See [METHOD.md](METHOD.md) for the training objective, timestamp conventions and differences from the original training procedure.
