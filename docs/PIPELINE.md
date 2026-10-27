# Pipeline map and boundaries

The main runnable entry point is `pipeline --config ...`: French videos and aligned subtitle text to ranked word/sign candidates. Independent commands still support precomputed embeddings and retraining. A short raw-video software trial completed; it is not a full corpus or linguistic accuracy evaluation.

| Stage | Recovered code / interface | Status |
|---|---|---|
| Subtitle-interval videos to poses | Portable runner using pose-format / MediaPipe Holistic | Short video trial completed; separate pose environment |
| Poses to sign intervals | Moryossef et al. segmentation, EAF SIGN tier | Short video trial completed; external dependency credited |
| Visual embeddings | Portable recovered Swin-Small/BOBSL weight mapping, uniform16 RGB profile | Backbone strictly loaded; raw trial completed; exact historical LSF settings unconfirmed |
| French VTT to subtitle segments | `reference/historical/01_vtt_to_segments_jsonl.py` | Historical CLI; synthetic subtitle conversion previously checked |
| Segments to word occurrences | `reference/historical/02_segments_to_word_instances.py` | Historical CLI; surface-normalized identity |
| Contextual French embeddings | `reference/historical/03_word_embeddings_camembert.py` | Historical CLI; CamemBERT dependency/download needed; not rerun here |
| spaCy metadata | `build_spacy_cache_fr_multi.py`, `augment_word_emb_meta_spacy.py` | Historical references; flags do not constitute lemma-based identity |
| Historical HDF5 to bags | `build_h5_index.py`, `make_training_shards_wordXsegment_spacyclean.py` | Historical key and relative-time assumptions; not a generic adapter |
| Text parts and indexed HDF5 to bags | `python -m sign_annotation build-bags` | Portable adapter; explicit time reference; small absolute/relative fixtures tested |
| Explicit embedding manifest to bags | `python -m sign_annotation prepare` | Portable, validates dimensions and timing |
| Raw French video and subtitle pipeline | `python -m sign_annotation pipeline` | Short software trial completed; configuration, logs and resumable subtitle units |
| Optional speech transcription | Standalone `src/sign_annotation/transcribe.py` | WhisperX adapter added; full speech-model execution not tested |
| Candidate clip export | `python -m sign_annotation export-clips` | Cuts selected ranks for human review |
| MIL-NCE training | `python -m sign_annotation train` | Portable trainer; mathematical objective tested against recovered code |
| New-data candidate prediction | `python -m sign_annotation predict` | Strict checkpoint loading; outputs absolute clip times |
| Similarity refinement | Separate implementation originally provided by Julie Lascar | Optional downstream integration; code not redistributed here |

## Why annotation is the first handoff

In this project, annotation can mean applying the trained word/clip alignment model to subtitle-linked candidate segments and exporting ranked labels and boundaries. Michele's exact intended entry point remains to be confirmed, but this core is useful both for inference with a recovered checkpoint and retraining on compatible new features.

The supplied manifest decouples that core from storage conventions on Lorena's disks. The raw-video runner now connects the upstream stages explicitly. Its profile is recorded separately from the historical-bag parity test; replacing encoders would change the method even if array dimensions stayed the same.
