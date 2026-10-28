# Environments

Use separate environments for the main pipeline and pose segmentation. The pose dependencies require NumPy <2. The pipeline calls the pose environment using the `pose_python` path in the config.

## Main environment

Use Python 3.10 or newer. Install a PyTorch/torchvision build for your hardware, then install the package from the repository root:

```sh
python -m pip install -e ".[upstream]"
```

Install FFmpeg separately and add it to PATH, or set its full path in the config. For `build-bags`, also install the HDF5 preprocessing dependencies:

```sh
python -m pip install -e ".[preprocessing]"
```

The video test used Python 3.10, torch 2.8.0+cu128, torchvision 0.23.0+cu128, transformers 4.57.1 and OpenCV 5.0.0.

## Pose environment

Create a separate Python 3.10 environment. From the repository root:

```sh
python -m pip install -r environments/pose-requirements.txt
```

Set `pose_python` to that environment's Python executable. A venv uses `Scripts/python.exe` on Windows or `bin/python` on Linux/macOS; a Windows Conda environment uses `python.exe` at its root.

Pinned packages include pose-format 0.9.0, MediaPipe 0.10.11, torch 2.4.1 and NumPy 1.24.4. Segmentation is pinned to commit `e3a020b969e022b745c2e98c996b83b2400dbe9c`, matching the tested installation.

The completed pose test used an existing Python 3.8.20 environment. The Python 3.10 installation recipe still needs a fresh-install check. The heavy MediaPipe model may download on first use, requiring write access to the pose environment.

## Optional speech environment

Install WhisperX in a third environment using its [installation instructions](https://github.com/m-bain/whisperX). Run `src/sign_annotation/transcribe.py` with that environment's Python. See [GETTING_STARTED.md](../docs/GETTING_STARTED.md) for the transcription command and [VALIDATION.md](../docs/VALIDATION.md) for test coverage.
