# Supporting experiment notes

Start with the [main reviewer notebook](../project_review.ipynb) for all comparisons.
Use [CURRENT_RESULTS.md](CURRENT_RESULTS.md) for the fixed 0.836 prompt rule and complete timing table.

These files preserve the detailed experiments and their limitations:

- [DEVELOPMENT.md](DEVELOPMENT.md): setup, commands, and experiment reproduction.
- [PRESENTATION_REVIEW.md](PRESENTATION_REVIEW.md): latest user-authored deck and corrections.
- [REPOSITORY_CLEANUP.md](REPOSITORY_CLEANUP.md): organization changes and protected files.
- [REPORT_NOTES.md](REPORT_NOTES.md): findings for the report/presentation and remaining work.
- [MLP_BASELINE.md](MLP_BASELINE.md): original tile MLP.
- [MLP_TUNING.md](MLP_TUNING.md): validation-only tuning study.
- [EXPANSION_EVALUATION.md](EXPANSION_EVALUATION.md): raw expansion audit and screening.
- [MLP_DATA_COMPARISON.md](MLP_DATA_COMPARISON.md): unchanged-configuration training-growth study.
- [CNN_BASELINE.md](CNN_BASELINE.md): spatial classifier.
- [PROMPT_BASELINE.md](PROMPT_BASELINE.md): frozen text encoder and probability predictor.

Model-specific executed notebooks are preserved in `../notebooks/`. Commands now
use `playability_project/scripts/`. Historical source snapshots in ignored output
folders describe the exact training code at the time of each run and are unchanged.
