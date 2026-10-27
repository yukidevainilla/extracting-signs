# Environments

Use two environments. Upstream pose segmentation requires NumPy <2; the MIL runtime can use newer PyTorch and NumPy. The runner launches the pose environment through `pose_python` in its JSON config.

## Main runtime

Use Python 3.10+ and a matching PyTorch/torchvision build. Then install this repository:

```sh
python -m pip install -e ".[upstream]"
```

The tested main runtime was an existing Python 3.10 environment with torch 2.8.0+cu128, torchvision 0.23.0+cu128, transformers 4.57.1 and OpenCV 5.0.0. It was not a fresh resolver installation. FFmpeg must be installed separately and available on PATH, or supplied by absolute path in the config.

## Pose environment

Create a separate Python 3.10 environment and install `pose-requirements.txt`. Put its Python executable path in `pose_python`. On Windows this often ends in `Scripts/python.exe` (venv) or `python.exe` (Conda); on Linux/macOS it often ends in `bin/python`.

The tested pose packages were pose-format 0.9.0, MediaPipe 0.10.11, torch 2.4.1 and NumPy 1.24.4. Installed distribution metadata identifies segmentation commit `e3a020b969e022b745c2e98c996b83b2400dbe9c`, pinned in the requirements. The local trial used an existing legacy Python 3.8.20 runtime; the fresh Python 3.10 environment recipe has not had a clean resolver test. The separate recovered source checkout on disk is a different revision (`4ac7b10b9878b6c60bbc14ba8ebe09af386f0cfe`), so it is not presented as the tested installation.

The optional heavy MediaPipe model may be downloaded on the first pose extraction. Environments without write permission to their packages should preinstall that asset before running.

## Optional speech environment

WhisperX has its own PyTorch/audio dependencies. Use a separate environment following its [official installation instructions](https://github.com/m-bain/whisperX), then run the standalone `src/sign_annotation/transcribe.py` adapter with that environment's Python. This adapter was added for the optional audio route; a complete speech-model execution is not part of the raw signing-video validation.
