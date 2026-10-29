# What changes with the data

Keep the settings for each recording setup in a JSON config and use a separate output folder for each experiment.

| Choice | What to do |
|---|---|
| One visible signer | Use a signer-centered video. The visual profile resizes then center-crops to 224x224. |
| Interpreter in a corner / multiple people | Prepare a stable signer crop first, preserving the original timeline. The pipeline does not identify the intended signer automatically. |
| Subtitles aligned to the signing | Use `subtitle_source: "provided"`; check timing on a few cues. |
| Spoken-language interpretation delay | Correct timing upstream. A reviewed constant offset is supported; variable lag requires a corrected subtitle file. |
| Supplied alignment checkpoint | Use the CamemBERT text encoder and BOBSL visual encoder used for training. |
| Another written language or another visual encoder | Supply the appropriate text/visual representations and retrain or validate a compatible MIL model. Equal dimensionality is not sufficient. |
| Very long subtitles | Split cues before running. The implementation refuses contexts above the historical 256-token limit instead of silently dropping words. |
| Very short sign candidates | `minimum_clip_frames: 1` uses uniform sampling of 16 frames, repeating frames where necessary. Setting it to 16 drops candidates shorter than 16 frames, consistent with the manuscript's stated rule. Record the choice. |
| Variable frame rate / unusual frame rate | The tested clip was constant 25 fps. Convert a short sample to constant frame rate and recheck subtitle timing before annotating the full video. |
| Stopwords, proper names and lemmas | Set `spacy_model` (historically `fr_core_news_md`) and optionally `drop_stopwords` / `drop_names`. Lemmas are exported as metadata; lexical identity is not silently replaced by lemmas. |
| Large corpus | Check a short run first. Remove `max_subtitle_segments` to process all cues and use `--resume` after an interruption. Estimate runtime and disk use from the short run. |

## Other languages

The subtitle language and the sign language are separate choices. Training on a new pair requires video/text examples from that pair and compatible text and visual encoders.

For the video command:

1. Set `text_model` to a model for the subtitle language. It must provide 768-dimensional hidden states through Transformers `AutoModel` and a fast tokenizer with character-offset mappings.
2. Set `text_revision` to a revision of that model, or remove the CamemBERT revision from the example config. Model revisions are specific to their repositories.
3. Use an alignment checkpoint trained with those encoders. Matching vector sizes alone is insufficient. With no compatible checkpoint, prepare the embeddings and train the alignment model first.
4. Set `language` to the audio language if using WhisperX. This field does not select the text encoder or translate subtitle words.
5. Choose a spaCy model for the subtitle language if using linguistic filters.

Subtitle text is normalized to NFC. Word extraction groups Unicode letters and digits and keeps apostrophes and hyphens within words. Languages without spaces between words, or with other word-boundary rules, need their own segmentation. Adapt tokenization or supply contextual word embeddings through the JSONL interface in [INPUTS.md](INPUTS.md).

Check sign segmentation and candidate quality on the target recordings as well. Changing sign language or recording style can affect both.

## Optional linguistic metadata

Install spaCy in the main environment and choose a model for the subtitle language. For example, the supplied CamemBERT setup used `fr_core_news_md`:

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

The runner records counts of filtered words. A multi-token surface word, such as a French elision, can overlap several spaCy tokens. Stopword filtering requires all overlapping tokens to be stopwords; named-entity filtering applies if any overlaps a recognized entity. One representative lemma is stored per word occurrence. It does not merge word identities or sign categories. Test coverage is recorded in [VALIDATION.md](VALIDATION.md).

## Encoder compatibility

The alignment checkpoint depends on the text and visual encoders used for training. Changing either encoder can require retraining even when the vector dimensions match. The video pipeline uses OpenCV decoding and float32 inference; differences from the original extractor are recorded in [VALIDATION.md](VALIDATION.md).
