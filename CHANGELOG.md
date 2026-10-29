# Changes

## 0.2.2

- Identified the Oxford BOBSL checkpoint by full-file checksum and compared all 351 retained tensors.
- Added `convert-bobsl` to reproduce the compatible backbone from an authorized local original.
- Documented the BBC/BOBSL terms and expanded the visual-model credit.
- Repeated the video pipeline with the regenerated backbone and matched the previous predictions exactly.
- Separated the MIL alignment download; this release does not redistribute BOBSL weights.

## 0.2.1

- Fixed word extraction for ligatures and decomposed accents; normalized subtitle text to NFC.
- Skipped VTT comment/style blocks and rejected malformed subtitle timestamps.
- Preserved dots inside video IDs when importing HDF5 embeddings.
- Published prediction CSVs and final checkpoints only after successful writes.
- Rejected non-finite checkpoints, complex embeddings and non-finite training updates.
- Checked input files in `doctor` and validated configuration booleans and timeouts.
- Verified cached embedding hashes and rebuilt incomplete or changed prepared bags.
- Checked source bounds and decoded duration when exporting review clips.
- Added a tested two-environment installation, dependency locks, model documentation and regression tests.

## 0.2.0

Initial package with embedding preparation, MIL-NCE training and prediction, the video/subtitle pipeline, clip export and documentation.
