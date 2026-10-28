# First delivery to a collaborator

Send these items separately:

1. The private repository URL and access to the recipient's GitHub account. The first-run entry point is `docs/START_HERE_MICHELE.md`.
2. The [private pilot release](https://github.com/yukidevainilla/sign-annotation/releases/tag/v0.2.0), containing `sign-annotation-weights.zip`. The recipient must have repository access. Extract this ZIP at the repository root; it creates `models/` with the compatible visual backbone and MIL alignment checkpoint. Hashes are in `docs/MODEL_ASSETS.md`. Weights are separate from the source tree and code ZIP.
3. The identity of the pilot dataset and its subtitle format. The recipient can begin with her own aligned French video/subtitles.

The recipient can first run the download-free synthetic MIL example in `examples/README.md`. The raw-video route then requires the documented environments, FFmpeg and model assets. Start with three subtitle intervals and inspect the CSV or exported clips before increasing the workload.

For this release, the scope is the configurable command-line pipeline and documentation. A GUI can be designed around the validated configuration once the collaborators agree on their inputs, preferred outputs and pilot workflow. Julie Lascar's refinement is an optional downstream connection; its original implementation is not redistributed in this repository.
