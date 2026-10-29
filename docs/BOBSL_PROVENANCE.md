# BOBSL backbone: source and conversion

The visual backbone comes from [Transpeller](https://github.com/prajwalkr/transpeller), the implementation accompanying *Weakly-supervised Fingerspelling Recognition in British Sign Language Videos* (Prajwal et al., BMVC 2022). The [BOBSL v1.2 page](https://www.robots.ox.ac.uk/~vgg/data/bobsl/bobslv1_2.html) links to this project in its June 2023 news entry.

## Identified original

The original file is [video-swin-s.pth](https://www.robots.ox.ac.uk/~vgg/research/transpeller/video-swin-s.pth), 704,132,654 bytes. On 29 October 2026, the complete file served by Oxford and the recovered local original had the same SHA-256:

```text
66cc040141aa4796ffc08bc00e80ee3869011d4af0965a53d8fe67fcac195ee0
```

The local `clean_checkpoint_v2.py` retained 351 visual-encoder tensors, changed their key prefix from `module.visual_encoder.` to `backbone.`, and omitted the two generator tensors. The output also omits the checkpoint's training metadata and optimizer state. All 351 retained tensors were compared with the recovered `bobsl_clean_backbone.pth`; their values are identical. The copies recovered from two local disks also have identical file hashes.

This conversion fixes checkpoint-format compatibility. It does not retrain the backbone, change its learned parameters or establish improved recognition accuracy. During inference, this package maps the backbone keys to torchvision's Video Swin Small and loads them strictly.

## Terms and redistribution

Transpeller explicitly places its code, models and annotations under the licensing terms on the [BOBSL website](https://www.robots.ox.ac.uk/~vgg/data/bobsl/). BOBSL uses a BBC agreement rather than a general-purpose open-source model license.

The [BBC's access page](https://www.bbc.co.uk/rd/projects/extol-dataset) describes non-commercial academic use by eligible institutions, individual authorization, secure storage and a 12-month permission period. It says dataset access is personal and colleagues must obtain their own permission instead of receiving a redistributed copy. Transpeller's statement makes these terms relevant to its released models as well.

No permission specifically allowing redistribution of this recovered checkpoint has been established for this repository. The full signed agreement, if one exists, has not been reviewed. Renaming keys, removing the generator or keeping a repository private does not establish a separate redistribution permission.

Use a copy obtained under the applicable authorization, and confirm any planned sharing with the rights holders. Do not treat the older release bundles as evidence of permission. Version 0.2.2 provides conversion code without redistributing the BOBSL checkpoint.

## Generate the compatible file locally

After obtaining permission and the identified original from its source, run this in the main environment:

```sh
python -m sign_annotation convert-bobsl --checkpoint path/to/video-swin-s.pth --out models/bobsl_clean_backbone.pth
```

The command checks the original checksum, retains the 351 backbone tensors and refuses to overwrite an existing output. It does not download files or accept license terms. The generated file loads through the same pipeline as the recovered cleaned copy. PyTorch serialization can change the whole-file checksum even when every tensor is identical.

See [BOBSL_VALIDATION.json](BOBSL_VALIDATION.json) for the source comparison and the video test using the regenerated backbone.

## Citation

K R Prajwal, Hannah Bull, Liliane Momeni, Samuel Albanie, Gül Varol and Andrew Zisserman. *Weakly-supervised Fingerspelling Recognition in British Sign Language Videos*. British Machine Vision Conference, 2022.

The BOBSL dataset citation and author list are available on the [official dataset page](https://www.robots.ox.ac.uk/~vgg/data/bobsl/).
