# Credits

The refinement method and its original implementation are by Julie Lascar (LISN). `src/sign_annotation/refinement/` is the version adapted for this study by Lorena de la Garza: GPU batching, per-word folders and French elisions. The February 2026 scripts are kept in `reference/refinement_feb2026/`. See [REFINEMENT.md](docs/REFINEMENT.md).

## Associated paper

*Extracting Signs from Weakly Aligned Sign Language Corpora: A Study on LSF and LSM*.

Lorena de la Garza, Julie Halbout, Julie Lascar, Niels Martinez-Guevara, Arturo Curiel, Michèle Gouiffès and Annelies Braffort.

The study covers LSF with French subtitles and LSM with Spanish text. The model files supplied here are for the CamemBERT/LSF setup.

The method uses MIL-NCE (Miech et al., 2020), pose-based sign segmentation (Moryossef et al., 2023), CamemBERT (Martin et al., 2020), and BOBSL visual representations. The study also draws on refinement work by Lascar et al. (2024) and Momeni et al. (2022). Links to the implementations are in [SOURCES.md](docs/SOURCES.md).

The identified BOBSL visual checkpoint was released with *Weakly-supervised Fingerspelling Recognition in British Sign Language Videos* by K R Prajwal, Hannah Bull, Liliane Momeni, Samuel Albanie, Gül Varol and Andrew Zisserman (BMVC 2022). Its conversion preserves the original backbone tensors; see [source and terms](docs/BOBSL_PROVENANCE.md).

Original preprocessing, training and export scripts are kept in `reference/historical/`. Their file hashes are recorded in `docs/PROVENANCE.json`.

No repository-wide redistribution license has been selected. Third-party code, models and datasets retain their own terms.
