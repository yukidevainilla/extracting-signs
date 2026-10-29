# Model weights

Download `sign-annotation-weights.zip` from the [v0.2.1 release](https://github.com/yukidevainilla/sign-annotation/releases/tag/v0.2.1), under **Assets**. Extract it at the repository root to create `models/`. The filenames match `configs/aligned.example.json`. A GitHub account with access to this private repository is required.

| Model | Used for | Installation |
|---|---|---|
| MediaPipe Holistic | Body, hand and face landmarks | Pose environment; the heavy model may download on first use |
| `model_E1s-1.pth` | Sign intervals from poses | Included with the pinned segmentation dependency |
| `bobsl_clean_backbone.pth` | Video Swin clip embeddings | Weights ZIP |
| `almanach/camembert-base` | Contextual French word embeddings | Hugging Face download or local model directory |
| `lsf_clipseek_2026-02-02_best.pt` | MIL text/visual alignment | Weights ZIP |
| WhisperX and a language-specific audio aligner | Optional speech transcription and timing | Separate WhisperX installation and downloads |

These are the assets for the supplied CamemBERT/LSF setup. Other subtitle languages need their own text encoder and a compatible alignment checkpoint; see [ADAPTATION.md](ADAPTATION.md).

## File hashes

```text
bobsl_clean_backbone.pth
SHA-256 62a1596051fda4a54d2e3c56e8b94109be9db283d89de96c91b7cf9194f024b4

lsf_clipseek_2026-02-02_best.pt
SHA-256 efc06ffdf3bc3b77dcb921610e8388130422383eebcb648b4153c01e0cdc30cd
```

The MIL checkpoint contains two linear 768-to-768 projections. It passed strict loading and comparison with the original predictor. Its connection to the previously exported clips remains unconfirmed. The BOBSL file's original download source and public redistribution terms also need confirmation; it is supplied here for private evaluation.

The example pins CamemBERT revision `a75967561c78f2aa81cc41045378d3b4ee25af9e`. Set `text_model` to a directory containing its config, tokenizer and weights for offline use. Model loading uses no custom remote Python code.

The source tree and code ZIP exclude model weights. `SHA256SUMS.txt` on the release page records hashes for both downloadable archives.
