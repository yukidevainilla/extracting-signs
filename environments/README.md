# Installation

The full pipeline was tested in two new Python 3.10 environments on Windows, with CPU PyTorch. The main environment runs embeddings and MIL-NCE; the pose environment runs MediaPipe and sign segmentation. Their NumPy requirements differ, so keep them separate.

Install Python 3.10, Git and FFmpeg first. Run the following commands from the repository root. Check `python --version` before creating the environments.

## Windows: tested CPU setup

```powershell
python -m venv .venv-main
.\.venv-main\Scripts\python.exe -m pip install --upgrade pip
.\.venv-main\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-main\Scripts\python.exe -m pip install -r environments/main-lock-win-py310.txt
.\.venv-main\Scripts\python.exe -m pip install -e .
.\.venv-main\Scripts\python.exe -m pip check

python -m venv .venv-pose
.\.venv-pose\Scripts\python.exe -m pip install --upgrade pip
.\.venv-pose\Scripts\python.exe -m pip install -r environments/pose-lock-win-py310.txt
.\.venv-pose\Scripts\python.exe -m pip check
```

In a config saved under `configs/`, set:

```json
"pose_python": "../.venv-pose/Scripts/python.exe",
"device": "cpu"
```

Run the tests with:

```powershell
.\.venv-main\Scripts\python.exe -m unittest discover -s tests -v
```

Use this same Python executable for the `doctor`, `pipeline` and `export-clips` commands in the guide. For example:

```powershell
.\.venv-main\Scripts\python.exe -m sign_annotation doctor --config configs/my_run.json
```

The pose environment may download MediaPipe's heavy pose model on first use. CamemBERT also downloads on first use unless `text_model` points to a local model directory. Keep the pose environment writable for its model download.

## CUDA

Install a matching torch 2.8.0 / torchvision 0.23.0 CUDA build in the main environment before the requirements file. Use the command for your platform from the [PyTorch installation page](https://pytorch.org/get-started/previous-versions/#v280). The pinned requirement versions accept the corresponding CPU or CUDA build. Set `device` to `auto` or `cuda`.

The earlier GPU check used CUDA 12.8. The fresh-install validation recorded here used CPU. Pose extraction and segmentation have their own environment and do not require the main runtime's CUDA build.

## Linux and macOS

Use Python 3.10 and the same two-environment layout. The Python paths end in `bin/python` instead of `Scripts/python.exe`. Install the appropriate PyTorch build, then use `main-requirements.txt` for the main dependencies and `pose-requirements.txt` for pose dependencies. Install the package with `python -m pip install -e .` in the main environment.

These systems have not been tested in this validation. The full lock files record the Windows installation; the shorter requirements files list the main version constraints for adapting it.

## Optional dependencies

- HDF5 import: included in the tested main environment; for a minimal installation, use `python -m pip install -e ".[hdf5]"`.
- spaCy filters: install spaCy and a model for the subtitle language as described in [ADAPTATION.md](../docs/ADAPTATION.md).
- WhisperX: use a third environment following its [installation instructions](https://github.com/m-bain/whisperX). Run `src/sign_annotation/transcribe.py` with that environment's Python.

The optional WhisperX and full spaCy routes are outside the completed video test. Results and versions are in [VALIDATION.md](../docs/VALIDATION.md).
