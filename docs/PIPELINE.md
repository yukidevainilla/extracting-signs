# Pipeline

The `pipeline` command processes a video and its subtitles. Each word is paired with the possible signs found in the same subtitle interval. MIL-NCE scores these word/clip pairs and exports the ranked candidates.

| Stage | Operation | Output |
|---|---|---|
| Subtitle clips | FFmpeg cuts each subtitle interval | MP4 clips |
| Poses | pose-format runs MediaPipe Holistic | `.pose` files |
| Sign segmentation | The pose segmentation model predicts SIGN intervals | ELAN `.eaf` files |
| Visual embeddings | BOBSL-pretrained Video Swin encodes each candidate clip | 768-dimensional vectors |
| Text embeddings | The configured text model encodes words in their subtitle context | 768-dimensional vectors |
| Bags | Group each word with the interval's visual candidates | Tensor shards |
| Alignment | MIL-NCE projects text and visual vectors and ranks their cosine similarities | `predictions.csv` |
| Review clips | FFmpeg exports candidates at a selected rank | MP4 clips and `clips.json` |

The visual encoder samples 16 frames per candidate, scales RGB values to `[0,1]`, resizes and center-crops to 224 × 224. Word vectors are averaged over their contextual subtokens and normalized. The example config uses CamemBERT. [ADAPTATION.md](ADAPTATION.md) covers frame sampling and encoder changes.

## Separate commands

Use `prepare` to import a JSONL manifest of embeddings, or `build-bags` to import text parts and indexed visual HDF5 files. `train` fits an alignment model; `predict` applies a compatible checkpoint. These commands share the bag format described in [INPUTS.md](INPUTS.md).

## Original scripts

`reference/historical/` contains the VTT conversion, tokenization, CamemBERT extraction, spaCy metadata, HDF5 indexing, training and prediction scripts used in the earlier experiments. They retain their original paths and dataset assumptions. Use the package commands for new runs.

## Optional stages

WhisperX can transcribe speech before annotation using its configured audio language. Its timestamps follow the audio and need to be checked against the signing. [GETTING_STARTED.md](GETTING_STARTED.md) describes this route.

Refinement (`refine-inputs`, then `refine`) turns the top-ranked candidates of each word into sign clips by keeping the part that recurs across occurrences. It follows Julie Lascar's method; see [REFINEMENT.md](REFINEMENT.md).

Software checks and differences from the earlier experiments are recorded in [VALIDATION.md](VALIDATION.md).
