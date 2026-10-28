# Sign annotation with MIL-NCE

This project links words in French subtitles to candidate sign intervals in a video. It extracts poses, segments possible signs, and compares their visual embeddings with contextual word embeddings using MIL-NCE. The result is a CSV of ranked candidates, with timestamps for reviewing or exporting clips.

The model uses the subtitle words as possible labels. A word may be absent from the signing, and several words may select the same interval. The predictions need to be checked against the video.

## Run on videos and subtitles

Start with the [installation and first-run guide](docs/GETTING_STARTED.md). You will need a video cropped around the signer, French subtitles aligned to the signing, FFmpeg, and the model weights.

The video pipeline uses two Python environments: one for embeddings and MIL-NCE, and one for pose extraction and segmentation. Installation commands and tested versions are in [environments/README.md](environments/README.md).

Download `sign-annotation-weights.zip` from the [release page](https://github.com/yukidevainilla/sign-annotation/releases/tag/v0.2.0) and extract it at the repository root. This creates the `models/` folder. The download requires access to this private repository.

Copy `configs/french_aligned.example.json` to `configs/my_run.json`. Set the video, subtitle, model and executable paths, then check the subtitle timing against the signer. Run these commands from the repository root:

```sh
python -m sign_annotation doctor --config configs/my_run.json
python -m sign_annotation pipeline --config configs/my_run.json
```

The example processes three subtitle intervals. Remove `max_subtitle_segments` from the config to process the full video. The output folder contains `predictions.csv`, poses, ELAN annotations, embeddings and stage logs. To continue an interrupted run with unchanged inputs and configuration:

```sh
python -m sign_annotation pipeline --config configs/my_run.json --resume
```

The guide also covers exporting review clips and using WhisperX when spoken French is available.

## Work with existing embeddings

The model uses 768-dimensional contextual CamemBERT word embeddings and BOBSL-pretrained Video Swin clip embeddings. Prepare a JSONL manifest as described in [INPUTS.md](docs/INPUTS.md), then run:

```sh
python -m sign_annotation prepare --manifest data/occurrences.jsonl --out data/bags
python -m sign_annotation predict --shards data/bags --checkpoint models/lsf_clipseek_2026-02-02_best.pt --out runs/predictions.csv --topk 3 --device auto
```

`build-bags` imports text-embedding parts and indexed visual HDF5 files. Its input formats and timestamp conventions are also documented in [INPUTS.md](docs/INPUTS.md).

## Train an alignment model

```sh
python -m sign_annotation train --shards data/train_bags --out runs/model --steps 15000 --batch-size 32 --grad-accum 8 --device auto
```

Training uses normalized linear projections, MIL log-sum-exp pooling and text-to-bag InfoNCE. Defaults are AdamW with learning rate `1e-4`, weight decay `0.01`, InfoNCE temperature `0.07`, and MIL temperature annealed from `0.10` to `0.05` over 6,000 steps. Each InfoNCE calculation compares 32 bags; gradient accumulation combines eight microbatches per optimizer update.

Split videos into training and evaluation sets before preparing bags. The trainer saves the final checkpoint. Differences from the original training scripts are listed in [VALIDATION.md](docs/VALIDATION.md).

## Examples and tests

[examples/README.md](examples/README.md) runs preparation, two training steps and prediction using a small set of synthetic embeddings. It requires no model downloads.

```sh
python -m unittest discover -s tests -v
```

The recorded checks include 14 software tests, prediction comparison on 24 LSF word occurrences, and a short video-to-prediction run. Test conditions and known limitations are in [VALIDATION.md](docs/VALIDATION.md).

## Documentation

- [Pipeline stages](docs/PIPELINE.md)
- [Model weights](docs/MODEL_ASSETS.md)
- [Adapting to other recordings](docs/ADAPTATION.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Optional refinement](docs/REFINEMENT.md)
- [Credits](CREDITS.md) and [implementation references](docs/SOURCES.md)

Julie Lascar supplied the refinement method and original implementation used in the associated research. That implementation is separate from this repository.

No redistribution license has been selected. Model and dependency terms are listed separately in the documentation. Corpus videos and human annotations are excluded.
