# Examples

## Synthetic embeddings

The `demo` command creates 12 word occurrences with synthetic embeddings. Run the following commands from the repository root to check preparation, training and prediction without downloading models:

```sh
python -m sign_annotation demo --out demo
python -m sign_annotation prepare --manifest demo/occurrences.jsonl --out data/demo_bags
python -m sign_annotation train --shards data/demo_bags --out runs/demo --steps 2 --batch-size 4 --grad-accum 2 --device cpu
python -m sign_annotation predict --shards data/demo_bags --checkpoint runs/demo/final.pt --out runs/demo/predictions.csv --topk 3 --device cpu
```

The prediction CSV should contain 36 rows. Use new output directories when repeating the example. The embeddings are artificial, so the scores have no linguistic meaning.

## Video and subtitles

Follow [GETTING_STARTED.md](../docs/GETTING_STARTED.md) with a short video and matching subtitles. The example config limits processing to three cues. Corpus videos are excluded from the repository.
