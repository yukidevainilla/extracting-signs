# Optional refinement: connection boundary

**Julie Lascar provided the refinement method and original implementation used in the collaborative work. Lorena subsequently optimized a local variant. That implementation is not redistributed in this repository.** The MIL-NCE pipeline is usable independently and exports candidates for review or a downstream refinement stage.

## What MIL provides

`predictions.csv` includes the source video ID, subtitle word occurrence, candidate clip key, rank, cosine score and absolute full-video start/end in seconds. A subtitle word is a weak lexical cue, not a verified sign gloss. Several words can select the same visual interval.

## What a refinement stage needs

A downstream adapter should provide:

- A consistent label-to-candidate bank, preserving source video and occurrence IDs.
- The dense temporal feature sequence for each candidate, rather than only the pooled 768-dimensional clip vector used by this MIL model.
- Explicit negative-example selection, with equivalent lexical forms handled consistently.
- A documented mapping from feature index to source video time: sampling stride, window center, FPS and the candidate's absolute offset.

Compare the adapter with Julie's reference implementation on a small shared fixture before interpreting new refinement results. The local optimized variant should be checked for CPU/GPU equivalence and timing conventions before it is connected. MIL similarity scores and downstream refinement scores are different quantities and should be stored separately.

For the first pilot, use the annotation CSV and review clips. If refinement is wanted, the collaborators can connect their agreed implementation at this boundary while preserving Julie's attribution.
