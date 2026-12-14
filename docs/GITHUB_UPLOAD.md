# Publishing this repository on GitHub

The largest single file is under 1 MB and the whole repository is about 24 MB, so no Git LFS is needed.
The web uploader accepts at most 100 files per upload, and this repository has about 140, so use the command line or GitHub Desktop.

## Command line
1. Create an empty repository on github.com (for example `SAC-XMPC-Sim`), without a README.
2. In this folder:
```bash
git init
git add .
git commit -m "SAC-XMPC simulation code, models, data, figures and tables (v1.0.0)"
git branch -M main
git remote add origin https://github.com/<your-account>/SAC-XMPC-Sim.git
git push -u origin main
```
3. Replace `<your-account>` in `README.md` and `CITATION.cff`.

## GitHub Desktop
File → Add local repository → choose this folder → "create a repository" → Publish repository.

## Archiving with a DOI (recommended for the Data availability statement)
Link the GitHub repository to Zenodo (zenodo.org → GitHub → enable the repository), then create a GitHub release (for example `v1.0.0`). Zenodo issues a DOI that can be cited in the manuscript.

## Before making the repository public
`manuscript/` holds the submitted manuscript. If the journal's policy or your preference is to keep it private until acceptance, delete that folder (or keep the repository private) before publishing.
