# Sign annotation with MIL-NCE

This package runs a configurable French video/subtitle annotation pipeline: subtitle intervals, MediaPipe poses, pose-based sign candidates, visual and contextual text embeddings, and MIL-NCE candidate prediction. It also exposes bag preparation, training and prediction independently. It is based on Lorena de la Garza's historical LSF experiments for *Extracting Signs from Weakly Aligned Sign Language Corpora: A Study on LSF and LSM*.

**Start here:** [New videos and subtitles: Michele's first-run guide](docs/START_HERE_MICHELE.md). The aligned-subtitle route has completed a short video-to-prediction software trial. It has not had a new linguistic accuracy evaluation; exact historical LSF feature reproduction and the checkpoint used for the previously delivered clips remain unconfirmed. Test evidence and its scope are recorded in `docs/VALIDATION.json` and `docs/RAW_VIDEO_VALIDATION.json`.

## New videos and subtitles

Install the two runtimes described in [environments/README.md](environments/README.md), obtain the model assets, and copy/edit `configs/french_aligned.example.json`. Start with one signer-centered video and three reviewed subtitle intervals:

```sh
python -m sign_annotation doctor --config configs/my_pilot.json
python -m sign_annotation pipeline --config configs/my_pilot.json
```

The output includes a prediction CSV, pose/ELAN files, model embeddings, logs and a run report. `pipeline --resume` reuses completed subtitle units when inputs/config/code are unchanged. `export-clips` cuts predicted candidates for human inspection. WhisperX is an optional speech-transcription adapter, described in the first-run guide; supplied aligned French subtitles do not require it.

## Install

Use Python 3.10 or newer in a separate environment. Install a PyTorch build suitable for your machine, then:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

Core dependencies are PyTorch and NumPy. Tested versions and results are recorded in `docs/VALIDATION.json`. Optional dependencies in `pyproject.toml` are starting requirements for the historical preprocessing scripts, not a fully validated environment lock for all video stages.

## Run the complete software demonstration

Run from this repository, using new output directories:

```sh
python -m sign_annotation demo --out demo
python -m sign_annotation prepare --manifest demo/occurrences.jsonl --out data/demo_bags
python -m sign_annotation train --shards data/demo_bags --out runs/demo --steps 2 --batch-size 4 --grad-accum 2 --device cpu
python -m sign_annotation predict --shards data/demo_bags --checkpoint runs/demo/final.pt --out runs/demo/predictions.csv --topk 3 --device cpu
```

The demo invents 12 occurrences and embeddings. It does not download models or include corpus videos. Commands refuse to overwrite existing outputs. A failed run may leave a partial output directory; use a fresh directory after correcting the input.

## Annotate new data with a trained checkpoint

1. Obtain contextual word embeddings and candidate clip embeddings using the same encoders and preprocessing as the checkpoint. The historical French method uses contextual CamemBERT and BOBSL-pretrained Video Swin representations, both 768-dimensional. Matching dimensions alone does not guarantee compatible representations.
2. Record each word occurrence and its candidate intervals in the input manifest described in [INPUTS.md](docs/INPUTS.md).
3. Run `prepare` and then `predict` with your alignment checkpoint:

```sh
python -m sign_annotation prepare --manifest new_data/occurrences.jsonl --out data/new_bags
python -m sign_annotation predict --shards data/new_bags --checkpoint /path/to/best.pt --out runs/new_predictions.csv --topk 5 --device auto
```

Historical `train_shard_*.pt` files can also be used directly if they contain the documented tensors and timing metadata. For recovered CamemBERT parts and indexed HDF5 visual vectors, use the `build-bags` adapter described in [INPUTS.md](docs/INPUTS.md). Overlap-based candidates can extend beyond subtitle boundaries; opt in explicitly with `--allow-segment-margin SECONDS` when exporting them. Checkpoint loading is strict: this CLI supports the historical **two linear 768-to-768 projections**. Other MLP/LayerNorm checkpoints require their matching architecture and will be rejected.

Each output row contains the occurrence, token, candidate key, index, rank, cosine score and full-video start/end in seconds. A cosine score is **not a calibrated probability**. `--topk 1` gives one candidate per occurrence, without claiming that the word must be signed. No abstention threshold is established for a new corpus.

This is weakly supervised candidate annotation: supplied subtitles define which words are considered. It is not open-vocabulary transcription of an unseen video without text.

## Train on a new corpus

```sh
python -m sign_annotation train --shards data/train_bags --out runs/new_model --steps 15000 --batch-size 32 --grad-accum 8 --device auto
```

The preserved objective uses normalized linear projections, dot-product similarities, masked log-sum-exp MIL pooling, and text-to-bag cross entropy. Defaults retain InfoNCE temperature 0.07, AdamW learning rate 1e-4, weight decay 0.01, gradient clipping 1.0 and MIL tau annealing from 0.10 to 0.05 over 6,000 steps.

The portable trainer uses float32, no clip truncation, a streaming shuffle buffer, and saves the final checkpoint. It does **not** reproduce the old automatic mixed precision, early stopping or composite model-selection procedure. Set up a separate held-out human evaluation before choosing checkpoints or reporting model quality. Split videos before building train/evaluation manifests to avoid leakage.

With batch size 32 and gradient accumulation 8, 256 examples contribute gradients to each optimizer update, but each InfoNCE calculation still compares only **32 bags**. Accumulation does not create 256 in-batch negatives. Repeated words and unexpressed subtitle words may also create noisy training signals. These properties are inherited from the original objective.

## Recovering the upstream pipeline

The historical source under `reference/historical/` documents VTT conversion, word tokenization, contextual embeddings, spaCy metadata and HDF5-based bag construction. See [PIPELINE.md](docs/PIPELINE.md) for the stage map and [ADAPTATION.md](docs/ADAPTATION.md) for choices that depend on the data. The unmodified reference scripts are not the portable entry point.

## Optional refinement and credits

The refinement method and original implementation were provided by **Julie Lascar**. Lorena optimized a local variant. That code is not redistributed here. The MIL pipeline can be used independently; [REFINEMENT.md](docs/REFINEMENT.md) describes the outputs a downstream refinement stage would consume.

Credits and source hashes are in [CREDITS.md](CREDITS.md) and `docs/PROVENANCE.json`. The source tree excludes corpus data, human annotations and model weights. Repository collaborators can download the recovered weights separately from the [private pilot release](https://github.com/yukidevainilla/sign-annotation/releases/tag/v0.2.0); see [MODEL_ASSETS.md](docs/MODEL_ASSETS.md) for installation and provenance. A redistribution license has not been selected; do not treat this private pilot as an unrestricted public release.
