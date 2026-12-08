# Repository organization

The Git repository is `C:\CS6640\Final Project`. Our project is in
`playability_project/`; the original dependency is in `MarioDiffusion Clone/`.

The December 7, 2026 cleanup organizes ancillary files without changing trained
models, raw data, saved predictions, split assignments, or paper content.

- Paper assets referenced by `main.tex` stay in `paper/figures/` and `paper/tables/`.
- Extended plots, tables, copied exports, historical timing, and revision snippets
  move into `paper/supporting/`.
- LaTeX intermediate files move into ignored `paper/.build/current/`.
- Presentation mapping/validation files move into `presentation/supporting/`.
- The latest user-edited presentation is copied from Downloads into
  `presentation/`; the earlier generated deck and its previews remain identified.
- README links describe the current six-page report plus its reference page.
- `prepare_paper_assets.py` keeps active tables aligned with the current paper
  and routes extended material into `paper/supporting/`.
- `package_paper.py` rebuilds the Overleaf ZIP from referenced source assets.

Every moved file is recorded with its original path, new path, and SHA-256 hash in
`repository_cleanup_manifest.json`. No files are deleted by this cleanup.
The upstream dependency and existing uncommitted work are preserved.

## Verification

All 31 moved files were verified byte-for-byte. Protected results, the reviewer
notebook, and paper source/PDF were unchanged. Documentation links resolve, the
active paper tables regenerate identically, and the Overleaf ZIP compiles to
six content pages plus one reference page. Eleven data-preparation tests pass.
The full suite could not load five model-related modules because PyTorch is not
installed in the available Python interpreters; no dependencies were installed.
`git diff --check` passes. No commit or push was made.
