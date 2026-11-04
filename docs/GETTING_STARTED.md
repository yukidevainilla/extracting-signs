# Annotating a video

Start with one video and three subtitle intervals. After checking the predicted candidates, use the same configuration to process more data.

## Inputs

Use a video cropped around the signer and subtitles in SRT or VTT format. The subtitles should follow the timing of the signing. WhisperX JSON with a `segments` array is also accepted.

If the video contains speech, [WhisperX](#transcribing-speech) can provide text and audio timestamps. Check those timestamps against the signer before annotation, especially for simultaneous interpretation. For recordings without subtitles or usable speech, supply text annotations first.

## Installation and weights

Follow [environments/README.md](../environments/README.md) to set up the main and pose environments. Install FFmpeg and make it available on PATH, or set its executable path in the config.

Download `sign-annotation-weights.zip` from the [v1.0.0 release](https://github.com/yukidevainilla/sign-annotation/releases/tag/v1.0.0), under **Assets**. Extract it at the repository root. It contains the BOBSL backbone, which is subject to the terms in [BOBSL_PROVENANCE.md](BOBSL_PROVENANCE.md), and the MIL alignment checkpoint. The layout is then:

```text
sign-annotation/
  configs/
  models/
    bobsl_clean_backbone.pth
    lsf_clipseek_2026-02-02_best.pt
  src/
```

The example config uses CamemBERT and the supplied LSF alignment checkpoint. CamemBERT downloads on first use. To work offline, set `text_model` to a local directory containing the model and tokenizer. [MODEL_ASSETS.md](MODEL_ASSETS.md) lists all models and the weight-file hashes.

For another subtitle language, choose a compatible encoder and alignment checkpoint as described in [ADAPTATION.md](ADAPTATION.md).

## Configuration

Place the video and subtitles in `data/input/`. Copy `configs/aligned.example.json` to `configs/my_run.json` and edit these fields:

| Field | Value |
|---|---|
| `videos[].id` | A unique ID for each video |
| `videos[].video` | Video path |
| `videos[].subtitles` | Subtitle path |
| `visual_checkpoint`, `alignment_checkpoint` | Paths to the two weight files |
| `pose_python` | Python executable in the pose environment |
| `ffmpeg` | Executable name or full path |
| `videos[].timeline_reviewed` | Set to `true` after checking subtitle timing |
| `output_dir` | A new output folder for this run |

Paths are relative to the **config file**. The example paths beginning with `../` refer to folders at the repository root.

Keep `max_subtitle_segments: 3` for the first run. Remove the field to process all cues. For a constant subtitle delay, use `subtitle_offset_seconds`: a value of `1.5` pairs a cue starting at 10 seconds with video starting at 11.5 seconds. If the delay varies, correct the subtitle file before running.

## Run

From the repository root, using the main environment. With the Windows setup in the installation guide, replace `python` below with `.\.venv-main\Scripts\python.exe`:

```sh
python -m sign_annotation doctor --config configs/my_run.json
python -m sign_annotation pipeline --config configs/my_run.json
```

For each subtitle interval, the program cuts a video clip, extracts poses and segments possible signs. The visual encoder represents the sign clips; the text encoder represents each word in its subtitle context. MIL-NCE ranks the visual candidates for each word.

To continue an interrupted run:

```sh
python -m sign_annotation pipeline --config configs/my_run.json --resume
```

Completed subtitle intervals are reused. Changes to input files, weights, configuration, main-runtime versions or pipeline code require a new output folder. Cached embeddings are checked by hash; changed or incomplete prepared bags are rebuilt. Partial final-stage outputs are kept under an `interrupted_...` name before rebuilding.

## Review the results

`predictions.csv` contains the word occurrence, rank, cosine score, candidate key and full-video start/end times in seconds. Rank 1 is the highest-scoring candidate. The cosine score is a similarity measure; it has no calibrated probability interpretation.

The run folder also contains:

- `report.json`: counts, model settings, runtime versions and output checksum.
- `<video_id>/seg_00000/`: subtitle clip, pose file, ELAN file, embeddings and logs.

To export five rank-1 candidates for review, using the example output folder:

```sh
python -m sign_annotation export-clips --config configs/my_run.json --predictions runs/annotation_run_001/predictions.csv --out runs/review_clips --rank 1 --limit 5
```

Adjust `--predictions` if you changed `output_dir`. The exported `clips.json` maps each MP4 to its word, source video, score and timestamps. Several words can point to the same clip.

## Refine into sign clips

Once a run has predictions for many occurrences of the same words, refinement keeps, for each word, the part of its candidates that recurs:

```sh
pip install -e .[refinement]
python -m sign_annotation refine-inputs --config configs/my_run.json --predictions runs/annotation_run_001/predictions.csv --out runs/refine_inputs
python -m sign_annotation refine --data-root runs/refine_inputs --out-dir runs/refined
```

A word needs at least two occurrences. [REFINEMENT.md](REFINEMENT.md) describes the options and how to read the output.

## Transcribing speech

In a separate WhisperX environment, set `--language` to the audio language. This example uses `fr`:

```sh
python src/sign_annotation/transcribe.py --video data/input/sample001.mp4 --out data/input/sample001.transcript.json --language fr --device cuda --ffmpeg ffmpeg
```

Review the text and timing against the signing, then set the resulting JSON as the `subtitles` file in the config. An automatic route is also available through `subtitle_source: "whisperx"` and `whisperx_python`; it uses audio timing and does not estimate interpretation delay.

See [ADAPTATION.md](ADAPTATION.md) for cropping, frame sampling, other languages and spaCy options. [VALIDATION.md](VALIDATION.md) records which routes have been tested.
