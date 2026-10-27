# Troubleshooting a pilot

| Message / symptom | Next action |
|---|---|
| Missing model file | Set the local visual/alignment weight paths. Public CamemBERT is a separate text model; it cannot replace either file. |
| Missing optional dependency | Install the `upstream` extra in the main environment; use the separate pose runtime for MediaPipe and segmentation. |
| `timeline_reviewed` error | Inspect subtitle-to-signer timing. Correct it and acknowledge it in the pilot config. |
| Cannot load MediaPipe `solutions` / NumPy errors | Use the tested legacy pose versions in `environments/pose-requirements.txt`, not an arbitrary new MediaPipe build. |
| First pose run needs a model download | Allow the official MediaPipe asset download in a writable pose environment, or preinstall the heavy model there. |
| No usable candidates | Inspect the EAF SIGN tier and pose/segmentation logs. Check signer crop, motion, short-clip threshold and cue duration. The runner does not invent fallback segments. |
| Incompatible checkpoint keys/shapes | Use the matching linear-768 MIL checkpoint or the correct model implementation. Do not ignore missing weights. |
| Subtitle exceeds 256 tokens | Split the cue into meaningful shorter intervals and review the revised timestamps. |
| CUDA out of memory | Run the pilot with `device: "cpu"`, or reduce concurrent applications; the upstream runner processes one visual candidate at a time. |
| Existing output directory | Choose a new directory or use `--resume` with unchanged inputs/configuration. |
| Resume detects changes | Keep the previous run and choose a new output directory. The cache is tied to inputs, model-file metadata, config and pipeline code. |
| WhisperX output looks plausible but signs are displaced | Speech alignment is not signer alignment. Review the delay/reformulation and correct the subtitle timeline. |

Stage logs live inside the run directory. Attach the failing stage's log and a minimal pilot config when asking a collaborator for help; avoid sending full corpus data unless needed and permitted.
