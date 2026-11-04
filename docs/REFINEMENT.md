# Refinement

MIL-NCE (`pipeline` or `predict`) chooses, for each word occurrence, a candidate interval from the pose segmentation. Refinement then looks at all the candidates chosen for the same word, finds the stretch of signing that recurs across them, and cuts it out as a sign clip. The LSF clips reviewed at LISN in February 2026 were produced this way.

The method and its original implementation are by Julie Lascar (LISN). The version here is the one used in February 2026, which adds GPU batching, per-word folders and handling of French elisions. `reference/refinement_feb2026/` keeps those scripts as they were run, and the tests compare the package against them.

## Commands

```sh
# 1. one clip per predicted candidate, grouped by word, with dense BOBSL features
python -m sign_annotation refine-inputs --config configs/my_run.json --predictions runs/annotation_run_001/predictions.csv --out runs/refine_inputs

# 2. mine the recurrent part of each word's clips
python -m sign_annotation refine --data-root runs/refine_inputs --out-dir runs/refined
```

Install the extras with `pip install -e .[refinement]`.

`refine-inputs` options:

| Option | Default | Meaning |
|---|---|---|
| `--rank` | 1 | which ranked candidate to use per occurrence |
| `--pad-before-frames`, `--pad-after-frames` | 7, 8 | frames added around the candidate, so that each 16-frame window is centred on one of its frames |
| `--margin-sec` | 0 | extra seconds on each side |
| `--core-sec` | none | fixed window around the candidate midpoint instead of the candidate itself |
| `--min-score` | none | skip candidates with a lower MIL cosine score |

It writes `videos/<word>/<word>_<video>_<n>.mp4`, `embeddings/<word>/<…>.npy` and `clips.csv`, which maps each clip back to its occurrence and source interval. Features are dense: a 16-frame window slid with stride 1. Preprocessing follows the February 2026 extraction notebook and differs from the MIL candidate encoder: frames are pre-resized (short side ≤ 384, long side ≤ 640), resized to 224 × 224 without cropping, and normalised with mean 0.45 and std 0.225. On real February clips, the package output matches the stored features (cosine similarity 1.0). A clip of N frames gives N − 15 rows, and row *i* is centred on frame *i* + 7.5. Clips shorter than 16 frames are skipped.

`refine` options (`python -m sign_annotation refine --help` lists them all):

| Option | Default | Meaning |
|---|---|---|
| `--sim-threshold` | 0.6 | cosine threshold for a time step to match another clip |
| `--l-threshold` | 0.2 | keep time steps with L above this |
| `--seq-threshold` | 4 | minimum run length, in feature steps |
| `--n-max` | 1000 | maximum number of positive clips per word |
| `--negatives` | `none` | `other-words` samples `--neg-ratio` (3) negatives per positive from other words |
| `--pad` | 0 | extra frames on each side of each mined clip |
| `--words` | all | restrict to some words |

The output has one folder per word with the mined clips, a CSV (frame span, mean L and L+), `scores.pkl`, plus `mining_log.csv` and `run_config.json` for the whole run. The defaults reproduce the February 2026 run.

## Method

For each time step *t* of each positive clip (a candidate for word *w*):

- **L+(t)** is the fraction of the other positive clips with a time step at cosine ≥ `sim_threshold` from *t*.
- **L−(t)** is the same fraction over negative clips, which are candidates for other words.
- **L(t) = L+(t) − L−(t)**.

Runs of at least `seq_threshold` consecutive steps with L > `l_threshold` become sign clips. Feature index *i* is cut from frame *i* + 7, the centre of its window.

## Notes on the February 2026 run

1. **Negatives were not used.** The run was made with positives only: with one folder per word, the code found no negatives and L− was 0 everywhere (the saved `d_Lmoins.pkl` files confirm it). Frames which recur in every clip of a word, such as rest poses or transitions, were therefore not penalised. `--negatives other-words` enables them.
2. **Word forms were mined separately** (*année* and *années* are different labels).
3. **Clip boundaries cover window centres only.** Each feature summarises 16 frames, so a cut can be shorter than the sign; `--pad` adds frames on each side.
4. In the original GPU path, negatives were counted once per batch of 128 clips; the CPU path counted them once per clip. The package counts once per clip on both paths. Because of note 1, this did not affect the February results.
5. Words with `_` in their name (for example `7_jim`) found no positives in the original code. The package takes every file in a word folder as a positive.
6. The February dense features were computed with the same procedure as `refine-inputs` (cosine similarity 1.0 on real clips). The clip windows follow the 7-before/8-after padding, which matches the length of the February LSF clips (candidate frames + 15). The LSM cut used a fixed 3-second core (`--core-sec 3`).

## Checks

`tests/test_refinement.py` covers the following:

- L+, L− and L match the February 2026 `Similarity` class (CPU path) to within 1e-6, with and without negatives, and `track_frames` matches on 200 random cases.
- On a synthetic dataset with a planted sign per word, more than 90 % of mined clips overlap the planted span, with and without negatives.
- The cut starts at frame *i* + 7 (checked on decoded frames), and the dense extractor gives one row per 16-frame window.
- Run on real February clips with the release backbone, `refine-inputs` reproduces the stored dense features (cosine similarity 1.0).

Separately from the tests, the package was run on the real February inputs for the word *1000* (15 clips). It produced the same 5 clips, with the same frame spans, as the February output.
