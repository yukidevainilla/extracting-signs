# Optional refinement

Julie Lascar supplied the refinement method and original implementation used in the research. That code is separate from this repository. The annotation output can be passed to a refinement implementation once the features and time coordinates match.

## Annotation output

`predictions.csv` includes the source video ID, word occurrence, candidate key, rank, cosine score and full-video start/end times in seconds. Subtitle words provide possible labels. Several words can select the same visual interval.

## Required inputs

A refinement adapter needs:

- A label-to-candidate index containing source video and word occurrence IDs.
- Dense temporal features for each candidate. The pooled 768-dimensional MIL clip vector alone is insufficient.
- A rule for selecting negative examples and handling related word forms.
- A mapping from feature indices to video time, including stride, window center, frame rate and the candidate's offset in the source video.

Compare the adapter with the reference refinement implementation on the same examples. Check CPU/GPU results and time coordinates before processing a larger set. Keep refinement scores in separate fields from the MIL cosine scores.
