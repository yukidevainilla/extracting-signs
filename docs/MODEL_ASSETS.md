# Which models are needed?

There are separate models for separate jobs. A MIL checkpoint alone cannot create video/text embeddings.

## Download the private pilot weights

Sign in to GitHub with an account that has access to this repository, open the [v0.2.0 release](https://github.com/yukidevainilla/sign-annotation/releases/tag/v0.2.0), and download `sign-annotation-weights.zip` under **Assets**. Extract it at the repository root. The resulting `models/` folder has both filenames used by `configs/french_aligned.example.json`, an asset manifest, and installation notes. The code ZIP does not include these weights.

Use the recovered assets for the private pilot. The visual backbone's original download provenance and public redistribution terms remain unconfirmed. Repository access is required to download the release assets.

| Asset | Role | How it is supplied |
|---|---|---|
| MediaPipe Holistic pose models | Convert RGB frames into body/hand/face landmarks | Installed with the pose runtime; the heavy pose model may download on first use |
| `model_E1s-1.pth` | Predict temporal SIGN intervals from the pose sequence | Bundled with the pinned sign-language-segmentation dependency |
| `bobsl_clean_backbone.pth` | Produce 768-dimensional Video Swin visual representations | Recovered local asset, supplied separately by Lorena |
| `almanach/camembert-base` | Produce contextual French word representations | Public Hugging Face model; revision pinned in the example config |
| `lsf_clipseek_2026-02-02_best.pt` | Compare word embeddings with visual candidates | Recovered linear-768 MIL checkpoint, supplied separately by Lorena |
| WhisperX speech + French audio aligner | Optional spoken-French transcription and audio timing | Downloaded separately when using the speech route |

## Recovered asset hashes

```text
bobsl_clean_backbone.pth
SHA-256 62a1596051fda4a54d2e3c56e8b94109be9db283d89de96c91b7cf9194f024b4

lsf_clipseek_2026-02-02_best.pt
SHA-256 efc06ffdf3bc3b77dcb921610e8388130422383eebcb648b4153c01e0cdc30cd
```

The core checkpoint passed strict architecture loading and historical-bag prediction parity tests. That does not establish that it is the exact checkpoint used for the previously delivered clips. The visual asset's original download provenance and redistribution terms still need confirmation before public distribution. Neither recovered weight file is included in the code archive.

The raw-video trial loaded public CamemBERT revision `a75967561c78f2aa81cc41045378d3b4ee25af9e`. A local directory containing its config, tokenizer and weights can be set as `text_model` for offline work. Models are loaded without custom remote Python code.
