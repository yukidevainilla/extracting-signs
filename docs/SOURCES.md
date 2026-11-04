# Implementation references

- [pose-format / video-to-pose documentation](https://github.com/sign-language-processing/pose): MediaPipe pose extraction and its CLI/configuration.
- [Sign Language Segmentation](https://github.com/sign-language-processing/segmentation): Moryossef et al. pose-based sign/sentence segmentation, ELAN output, model weights and citation. The tested installed distribution identifies commit `e3a020b969e022b745c2e98c996b83b2400dbe9c`; the separate recovered source checkout is `4ac7b10b9878b6c60bbc14ba8ebe09af386f0cfe`.
- [CamemBERT model repository](https://huggingface.co/almanach/camembert-base) and [Transformers model documentation](https://huggingface.co/docs/transformers/model_doc/camembert): French contextual text representations. The local raw-video trial used revision `a75967561c78f2aa81cc41045378d3b4ee25af9e`.
- [WhisperX](https://github.com/m-bain/whisperX): optional speech transcription and audio alignment. This does not estimate a signer's interpretation delay.
- [Transpeller](https://github.com/prajwalkr/transpeller): the identified BOBSL Video Swin Small checkpoint. [BOBSL_PROVENANCE.md](BOBSL_PROVENANCE.md) records its verified checksum, unchanged backbone tensors and applicable terms, checked on 29 October 2026.
- The original visual extractor defines the weight mapping and frame sampling. Training and export script hashes are in `PROVENANCE.json`.
- The collaborative LSF/LSM manuscript and Julie Lascar's refinement method are credited in [CREDITS.md](../CREDITS.md). The adapted refinement code is in `src/sign_annotation/refinement/`, and the February 2026 scripts are in `reference/refinement_feb2026/`. The manuscript is not redistributed with this package.

Online project references were checked on 26 October 2026. Their latest dependency instructions can change; use the recorded local validation versions when diagnosing a difference.
