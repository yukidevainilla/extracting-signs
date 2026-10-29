# Model and timestamps

## Word occurrences and candidate clips

Each subtitle interval supplies a set of candidate sign clips. For each word in that subtitle, the text encoder produces a contextual vector. A training item, called a bag, pairs that word vector with all candidate clip vectors from the interval.

The text vector has shape `[768]`; the clip vectors have shape `[K, 768]`, where K can vary between subtitles. Several word occurrences can therefore share the same candidates. The supplied model uses CamemBERT text vectors and BOBSL-pretrained Video Swin vectors.

## Alignment

`MILAlign` has one linear 768-to-768 projection for text and another for video. Both outputs are L2-normalized. Prediction ranks candidates by their dot product with the projected word vector, which is their cosine similarity.

The model scores proposed intervals. Their boundaries come from the pose segmentation and frame sampling stages; the alignment model does not adjust those boundaries.

## Training objective

For a batch of B word/bag pairs, the loss compares every word with every bag. Masked log-sum-exp combines the clip scores within each bag. Cross entropy treats the B matching pairs on the diagonal as positives and the other bags as negatives.

`tau` controls the log-sum-exp pooling, while the InfoNCE temperature scales the bag logits. Padding is masked out. Larger candidate sets can change the pooled score, so keep segmentation settings consistent when comparing experiments.

Gradient accumulation combines updates across microbatches. With batch size 32 and accumulation 8, an optimizer update uses 256 examples, but each contrastive calculation sees 32 bags. Repeated words and words absent from the signing introduce noise into the supervision.

The trainer uses float32, clips gradient norms to 1.0 and saves the final checkpoint. It does not perform validation-based checkpoint selection or resume interrupted training. Split by source video before building training and evaluation bags.

## Time coordinates

The JSONL input uses seconds relative to the full source video. Inside a bag, candidate times are stored relative to the subtitle segment. Prediction adds the segment start once when writing full-video timestamps to the CSV.

In the video pipeline, candidate boundaries are quantized to decoded frame indices. The recorded times describe the selected frame interval, with an exclusive end frame. The exporter uses those full-video times to cut review clips and records the actual exported duration.

`--allow-segment-margin` is an explicit allowance for candidates that overlap a subtitle boundary. It preserves their coordinates. The HDF5 adapter reports the largest overhang needed by its output.

## Reading a prediction

Rank 1 is the highest-scoring candidate in the bag. A subtitle word may have no corresponding sign, and different words may select the same interval. Scores are similarities, with no calibrated probability or established rejection threshold for a new corpus.

Check a labeled sample from the target recordings before using the results as annotations. Software tests and model comparisons are recorded in [VALIDATION.md](VALIDATION.md).
