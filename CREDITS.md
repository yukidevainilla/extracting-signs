# Credits

Julie Lascar supplied the refinement method and original implementation used in the associated research. The refinement code is separate from this repository. [REFINEMENT.md](docs/REFINEMENT.md) describes the inputs needed to connect it to the annotation output.

## Associated paper

*Extracting Signs from Weakly Aligned Sign Language Corpora: A Study on LSF and LSM*.

Lorena de la Garza, Julie Halbout, Julie Lascar, Niels Martinez-Guevara, Arturo Curiel, Michèle Gouiffès and Annelies Braffort.

The study covers LSF with French subtitles and LSM with Spanish text. The model files supplied here are for the CamemBERT/LSF setup.

The method uses MIL-NCE (Miech et al., 2020), pose-based sign segmentation (Moryossef et al., 2023), CamemBERT (Martin et al., 2020), and BOBSL visual representations. The study also draws on refinement work by Lascar et al. (2024) and Momeni et al. (2022). Links to the implementations are in [SOURCES.md](docs/SOURCES.md).

Original preprocessing, training and export scripts are kept in `reference/historical/`. Their file hashes are recorded in `docs/PROVENANCE.json`.

No repository-wide redistribution license has been selected. Third-party code, models and datasets retain their own terms.
