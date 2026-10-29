# Sharing the repository

For a private repository, invite collaborators through GitHub's **Settings → Collaborators → Add people**. They must accept the invitation before opening the repository or downloading release assets.

Share these links:

- [Getting started](GETTING_STARTED.md)
- [Model weights](MODEL_ASSETS.md)
- [Release downloads](https://github.com/yukidevainilla/sign-annotation/releases/tag/v0.2.2)

The code ZIP contains the source and documentation. Extract the alignment ZIP at the repository root to create `models/`. Each collaborator must obtain the BOBSL backbone under the applicable authorization and follow [the conversion guide](BOBSL_PROVENANCE.md). A private invitation does not establish permission to redistribute third-party weights. Test the installation with the synthetic example, then process a short video and inspect the candidates.
