# What changes with the data

The same pipeline structure can be reused, but its assumptions must match the recording setup. Keep these choices in versioned JSON configs and use a separate run directory for each experiment.

| Choice | What to do |
|---|---|
| One visible signer | Use a signer-centered video. The visual profile resizes then center-crops to 224x224. |
| Interpreter in a corner / multiple people | Prepare a stable signer crop first, preserving the original timeline. The pipeline does not identify the intended signer automatically. |
| Subtitles already aligned to LSF | Use `subtitle_source: "provided"`; check timing on a small pilot. |
| Spoken-language interpretation delay | Correct timing upstream. A reviewed constant offset is supported; variable lag requires a corrected subtitle file. |
| French text | The recovered setup uses contextual CamemBERT word embeddings. |
| Another written language or another visual encoder | Supply the appropriate text/visual representations and retrain or validate a compatible MIL model. Equal dimensionality is not sufficient. |
| Very long subtitles | Split cues before running. The implementation refuses contexts above the historical 256-token limit instead of silently dropping words. |
| Very short sign candidates | `minimum_clip_frames: 1` retains the recovered extractor's uniform-16 resampling, repeating frames where necessary. Setting it to 16 drops candidates shorter than 16 frames, consistent with the manuscript's stated rule. Record the choice. |
| Variable frame rate / unusual frame rate | The tested clip was constant 25 fps. Normalize a pilot to constant frame rate before annotation and recheck subtitle timing. Frame-count-to-time conversion depends on a consistent video timeline. |
| Stopwords, proper names and lemmas | Set `spacy_model` (historically `fr_core_news_md`) and optionally `drop_stopwords` / `drop_names`. Lemmas are exported as metadata; lexical identity is not silently replaced by lemmas. |
| Large corpus | Pilot first. Remove `max_subtitle_segments`, retain logs and use `--resume` for completed subtitle units. Runtime/disk capacity must be assessed before scaling. |

## Optional linguistic metadata

Install spaCy in the main environment and obtain its French model using spaCy's official model tooling. The historical code used `fr_core_news_md`:

```sh
python -m pip install spacy
python -m spacy download fr_core_news_md
```

Then add to the JSON config:

```json
"spacy_model": "fr_core_news_md",
"drop_stopwords": true,
"drop_names": true
```

The runner records counts of filtered words. A multi-token surface word, such as a French elision, can overlap several spaCy tokens. Stopword filtering requires all overlapping tokens to be stopwords; named-entity filtering applies if any overlaps a recognized entity. A single representative lemma is stored for convenience, not treated as a sign-language gloss or evidence that two sign categories are identical. This optional spaCy route has not been exercised in the raw-video trial.

## Compatibility with the historical method

The linear alignment architecture and MIL loss were compared numerically against the recovered training code. Historical-bag prediction was also compared directly against the old exporter.

The new raw-video integration uses the recovered Swin-Small weight mapping and uniform16 RGB/255, Resize224 and CenterCrop224 profile. It uses OpenCV frame decoding and float32 inference. The recovered visual script was configured for LSM and used Decord and CUDA autocast; the exact LSF extraction configuration has not yet been recovered. The new video route is therefore an executable integration, not proof of exact historical LSF feature reproduction. Store its profile with the results and evaluate a representative human-labeled pilot before reporting accuracy or training on a large corpus.
