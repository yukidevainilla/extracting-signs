# First run: new French videos and subtitles

The goal is to produce **ranked word/sign candidates with video timestamps**. You can inspect the CSV or export short clips for human review. Start with one short video and three subtitle intervals; scale up after checking the results.

## 1. Choose the text source

| Your material | Use this route |
|---|---|
| LSF video with French subtitles already aligned to the signer | Use the supplied SRT/VTT directly. This is the closest route to the Mediapi setup. |
| Video with spoken French but no subtitles | Transcribe the audio with WhisperX, then inspect the resulting text/timing against the signer. |
| Simultaneous interpretation | Check interpretation delay and reformulation. Audio-aligned timestamps alone are insufficient. Correct the subtitles or provide a reviewed constant offset for a pilot. |
| Signing video without subtitles or usable speech | Supply text/annotations first. This model does not infer an unrestricted transcription from signing alone. |

For the historical French route, **CamemBERT encodes the French text**. WhisperX is optional and transcribes speech; it does not read the signing. A drifting interpretation delay needs a reviewed time-varying alignment prepared upstream, not a single constant offset.

## 2. Install the two runtimes and obtain the assets

Follow [environments/README.md](../environments/README.md). The main runtime runs the embeddings and MIL model; the separate pose runtime runs MediaPipe/pose-format and sign segmentation. Install FFmpeg and check that it is callable, or supply its full path in the config.

While signed in with an account that has access to this private repository, open the [v0.2.0 pilot release](https://github.com/yukidevainilla/sign-annotation/releases/tag/v0.2.0). Download `sign-annotation-weights.zip` from **Assets** and extract it at the repository root. This creates `models/` containing the visual BOBSL backbone and compatible MIL alignment checkpoint, matching the example config. The weights are separate from the code archive. CamemBERT is downloaded from its official public model repository on first use, or can be supplied as a local directory. See [MODEL_ASSETS.md](MODEL_ASSETS.md) for the expected assets and hashes.

## 3. Prepare one pilot config

Put a video and its subtitles in `data/input/`. Copy `configs/french_aligned.example.json` to `configs/my_pilot.json` and edit:

- Video and subtitle paths; IDs must be unique.
- The two model-weight paths.
- `pose_python`: the Python executable inside the pose environment.
- `ffmpeg`: executable name or full path.
- `timeline_reviewed`: change to `true` after checking the subtitle intervals against the signer.

Paths inside a config are relative to the **config file**, not to the terminal's current directory. Keep `max_subtitle_segments: 3` for the first run. Remove that field to process all subtitles. Keep a new `output_dir` for each experiment.

For a constant timing correction, `subtitle_offset_seconds: 1.5` means that a cue starting at 10 seconds is paired with video starting at 11.5 seconds. The value should come from checking the video, not from a default assumption.

## 4. Check and run

From the repository root in the main environment:

```sh
python -m sign_annotation doctor --config configs/my_pilot.json
python -m sign_annotation pipeline --config configs/my_pilot.json
```

The stages run in this order:

```mermaid
flowchart LR
  A[Video + aligned French text] --> B[Cut subtitle intervals]
  B --> C[MediaPipe poses]
  C --> D[Pose-based sign candidates]
  D --> E[Video Swin embeddings]
  A --> F[Contextual CamemBERT word embeddings]
  E --> G[Word / visual candidate bags]
  F --> G
  G --> H[MIL-NCE checkpoint]
  H --> I[Ranked candidates + timestamps]
```

To continue an interrupted job with unchanged inputs, weights and configuration:

```sh
python -m sign_annotation pipeline --config configs/my_pilot.json --resume
```

Completed subtitle segments are reused. Partial final stages are preserved under an `interrupted_...` name before being rebuilt. Changed config, source file metadata or pipeline code requires a new run directory.

## 5. Inspect the output

- `predictions.csv`: word occurrence, rank, cosine score, candidate key and full-video start/end in seconds.
- `report.json`: processed/filtered counts, model profile, runtime versions and output checksum.
- `<video_id>/seg_00000/`: subtitle clip, `.pose`, `.eaf`, embedding arrays, completion record and stage logs.

Rank 1 means the model's highest-scoring candidate, not a verified annotation. A cosine score is not a calibrated confidence probability, and thresholds from a previous corpus should be reassessed on new material.

For five short review clips:

```sh
python -m sign_annotation export-clips --config configs/my_pilot.json --predictions runs/french_pilot_001/predictions.csv --out runs/pilot_review_clips --rank 1 --limit 5
```

`clips.json` links each exported MP4 to its word, source, score and times. Duplicate visual clips for different words are possible because several subtitle words share the same candidate bag.

## Optional: transcribe French speech

In a separate WhisperX environment:

```sh
python src/sign_annotation/transcribe.py --video data/input/sample001.mp4 --out data/input/sample001.fr.json --language fr --device cuda --ffmpeg ffmpeg
```

This performs speech transcription and audio word alignment. **Review the resulting JSON against the signing**, correct its segment timing/text if needed, then use that JSON as the `subtitles` file in the provided-subtitle config. This review-first route is recommended for a pilot. An automated `subtitle_source: "whisperx"` route also exists for already understood recording setups; set `whisperx_python` to its runtime, but it does not estimate interpretation delay.

## Adaptation and next experiments

See [ADAPTATION.md](ADAPTATION.md) for crop, language, timing, short-clip handling and optional spaCy filters. Use the existing `train` command if a new alignment model is needed. Keep evaluation videos separate from training videos. Julie Lascar's refinement is a separate optional stage, documented and credited in [REFINEMENT.md](REFINEMENT.md).
