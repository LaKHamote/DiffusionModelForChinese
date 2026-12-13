# Documentation refresh — review notes

**Inputs:** README and 10 Markdown docs captured at Git `285b91f`, plus supplied description of the merged domain/scaling PR. **Not performed:** reading current Python modules, TOML configs, checkpoints, or CLI `--help`; therefore this is a documentation proposal, not verified executable documentation.

## Why refresh was necessary

- Root README, architecture, data, definitions, objective, limitations and results still describe **only the old SWWC model**, despite the merge introducing SWPC and joint.
- Root README lists **33.62M** as current, whereas newer PR tables report approximately **35M 1×** models across three domains. These are not the same run.
- `docs/RESULTS.md` previously stopped at the old 93.3% SWWC canonical test SVR; the newer selected SWWC run is reported as 95.0%. We archived all original text instead of overwriting history.
- `docs/COMMANDS.md` previously used `uv run -m ...`; proposed syntax uses `uv run python -m ...`.
- README referenced a roadmap doc not present in the supplied snapshot; this proposal avoids relying on that unverified link.
- No existing standalone explanation of `DomainKind`, joint nesting, and `MSEQ` was supplied.
- Scaling (8/16/32 layers), 54 eval reports, per-domain data and structural diagnostics were not reflected in docs.

## Must verify before merge

1. Actual source locations and public names for `DomainKind`, encoders, vocabulary builders, validators and `MSEQ` grammar rules.
2. Actual three-domain config filenames and CLI `--help` options; update `COMMANDS.md` accordingly.
3. Exact parameter counts for each 16- and 32-layer configuration; inspect configs and model parameter printouts.
4. Whether depth is a model input, an optional configuration, or merely stored in dataset records.
5. Exact criterion used to save `best_sv.pt` in all domains vs the independent validation-SVR selection of the published checkpoint.
6. Confirm parser/serializer corpus totals and vocabulary sizes from current data rather than solely from paper.
7. Confirm the published runs' Git SHA and run/checkpoint files; `285b91f` is the documentation snapshot's SHA, not necessarily every run's training SHA.
8. Confirm what additional scripts implement report aggregation and evaluation resumption; the PR describes those utilities but not their command-line entry points.

## Change philosophy

Do not delete historical figures or invent code/API signatures. New `RESULTS.md` summarizes the current selected runs, `SCALING.md` contains the capacity experiment, `DOMAINS.md` documents the conceptual domain refactor, and `HISTORY_SWWC_BASELINE.md` archives the **unaltered original** `RESULTS.md`. Additional revisions should be made against the implementation tests and configs.
