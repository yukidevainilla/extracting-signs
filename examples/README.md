# Small examples

## Installation and MIL smoke test

The built-in `demo` command creates **synthetic embeddings**, not sign-language data. It is small, has no model downloads and is suitable for checking the MIL preparation/training/prediction commands:

```sh
python -m sign_annotation demo --out demo
python -m sign_annotation prepare --manifest demo/occurrences.jsonl --out data/demo_bags
python -m sign_annotation train --shards data/demo_bags --out runs/demo --steps 2 --batch-size 4 --grad-accum 2 --device cpu
python -m sign_annotation predict --shards data/demo_bags --checkpoint runs/demo/final.pt --out runs/demo/predictions.csv --topk 3 --device cpu
```

Expected output: 12 word occurrences and 36 prediction rows at top-3. This is a software check, not a sign-recognition or linguistic evaluation. Use new output directories if you have already run these commands.

## Real-video pilot

Use one short signer-centered video you are authorized to process and its matching subtitles, following [Michele's guide](../docs/START_HERE_MICHELE.md). The example config limits processing to three subtitle cues.

Corpus videos and their pretrained weights are separate from this repository. A future example-video bundle should include its provenance, permissions, exact subtitle alignment and model profile. No corpus clips have been repackaged as demonstration data here.
