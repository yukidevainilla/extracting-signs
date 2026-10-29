# Embedding inputs

The `prepare` command reads JSONL: one object per contextual word occurrence. All input times are **absolute full-video seconds**. Paths to `.npy` files resolve relative to the manifest. Arrays must be numeric, finite and loadable with `allow_pickle=False`.

```json
{"occurrence_id":"video01-seg2-word3","token":"enfants","video_id":"video01","segment_start":10.0,"segment_end":16.0,"text_embedding":"text/occurrence.npy","visual_embeddings":"visual/segment.npy","candidates":[{"key":"clip0","start":10.0,"end":12.0},{"key":"clip1","start":12.0,"end":14.0},{"key":"clip2","start":14.0,"end":16.0}]}
```

`text_embedding` has shape `[768]`. `visual_embeddings` has shape `[K,768]`, where row order exactly matches `candidates`. Each word occurrence has its own contextual text vector; several words may share a segment's visual candidate matrix. Training requires at least two candidates per bag and at least two bags per microbatch. Prediction permits a single candidate.

Candidate keys must be unique within each bag. By default every candidate interval must lie inside its supplied segment, with start < end. For overlap-based historical bags, pass an explicit `--allow-segment-margin SECONDS` to `prepare` and `predict`. This permits an overhang without changing or clamping any coordinates. Use nonempty occurrence and video IDs. `prepare` rejects duplicate occurrence IDs within its input manifest. It lowercases tokens with NFC normalization while preserving accents and keeps the original form in `meta.raw_word`. Optional `lemma` is retained as metadata but does not merge words or change their embeddings.

Each prepared bag has the following structure:

```python
{
    "text": FloatTensor[768],
    "video": FloatTensor[K,768],
    "meta": {
        "token": "enfants",
        "occurrence_id": "video01-seg2-word3",
        "video_id": "video01",
        "yt_id": "video01",
        "seg_start_abs": 10.0,
        "seg_end_abs": 16.0,
        "sign_keys": ["clip0", "clip1", "clip2"],
        "sign_times_rel": [[0.0,2.0], [2.0,4.0], [4.0,6.0]]
    }
}
```

The relative coordinates are internal. Prediction adds `seg_start_abs` exactly once when exporting `pred_abs_s` and `pred_abs_e`. Do not feed subtitle-level start/end to a clip cutter as if they were detected sign boundaries.

The raw-video runner also retains `word_idx`, character offsets, subtitle segment ID, original word form and subtitle text in the bags for traceability. Candidate labels remain subtitle cues rather than guaranteed sign-language glosses.

Only load tensor shards/checkpoints from trusted collaborators. The package uses PyTorch's restricted `weights_only=True` loader and never falls back to unrestricted pickle loading.

## Text parts and visual HDF5

```sh
python -m sign_annotation build-bags --word-emb-dir /path/to/word_parts --sign-h5 /path/to/visual.h5 --h5-index /path/to/h5_index.jsonl --time-reference relative --out data/new_bags --max-items 100
```

Install the HDF5 extra with `python -m pip install -e ".[hdf5]"` for this adapter. Each `word_emb_part_*.pt` is a dictionary with `emb` `[N,768]` and `meta` of length N. Metadata must include `video_id`, `segment_key` (`video|seg_id|start_ms|end_ms|...`), `word_idx`, and `word_norm` or `word_raw`.

The index is JSONL with `k` (HDF5 dataset key), `vid`, `seg_id`, `s`, `e`; each HDF5 dataset is one `[768]` vector. You must specify whether index times are relative to the subtitle segment or absolute full-video seconds. The original French data uses relative index times. Check this convention when importing another feature source. Video IDs are lowercased and known media extensions such as `.mp4` are removed when joining the files. Dots within an ID are preserved: `session.01.mp4` becomes `session.01`. Use consistent IDs across the text parts and HDF5 index.

`--margin-sec` controls which candidates **overlap** the subtitle interval, not their maximum duration. The output `manifest.json` reports unmatched/filtered occurrences and the largest candidate overhang. For prediction, explicitly allow at least that overhang using `--allow-segment-margin`. A failed preparation leaves an `.incomplete` marker and is rejected by training/prediction.

Optional `--drop-stopwords` and `--drop-names` use existing metadata fields. Missing requested filter fields cause an error rather than silently retaining unfiltered data. No automatic lemma merging is performed.
