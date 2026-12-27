# Release notes

## 0.8.2 (27 December 2026)

- Add supplementary numerical verification records and portable runners in `experiments/numerical_checks/` covering genome-scale sensitivity step scaling (Section 3.6.5), exchange-flux variability at maximal growth (Sections 4.1.4.3 and 6.3.1), conditional log-parameter calibration identifiability (Appendix B.1), conditional MLP L-BFGS stopping diagnostics (Section 6.7.2), and the low-glucose policy survey plus direct KKT verification for condition C1, target 2, seed 3101 (Section 6.7.4).
- Align dataset-split terminology (`held-out test` observations) in top-level documentation with the thesis text and refresh `release_manifest.json`.

## 0.8.1 (13 December 2026)

- Use the biomass reaction flux directly for the paired yeast comparison and tighten the flux-bound margin and barrier parameter.
- Include concentration and amount records, secretion switch times and plot checks for Section 4.1.5.

## 0.8.0 (13 December 2026)

- The numerical checks include the bound sensitivity comparison, anaerobic yeast diagnosis, cross-model control benchmark and variational sensitivity comparison. The public records include the reported summaries and a runnable comparison against the 72 archived policy files.
- The model index includes the additional reaction metadata used for the anaerobic diagnosis. The release manifest covers the files in this snapshot, excluding itself.
- The installation report records both the original endpoint comparison and a separate numerical check with tighter integration, an explicit ratio bound and both target decisions. Use `python tools/verify.py --strict-replay` to require the historical endpoint tolerances. On the review computer all six historical comparisons failed while all six numerical checks passed. The archived controls, tables and reference endpoints retain their original values.

## 0.7.0 — 25 October 2026

- Twenty case workflows include numerical/experimental yeast assessment and terminal recovery under sensing and actuation limits.
- Yeast assessment retains signed numerical decomposition, the incomplete chronological forecast, 92 primary external cases and 20 recalibration cases, with source/input locks and calibrated-versus-held-out roles.
- Control results retain all per-grid outcomes, independent deployment records, continuous candidates and solver statuses. Strict endpoint-audit failures and unresolved grid calculations remain explicit.
- New command interfaces verify distributed records and prepare isolated calculations. Optional transition caches are excluded with identity and regeneration records.
- Manuscript text, drafts, reconstruction matrices and installed dependencies are excluded.

## 0.6.0 — 24 October 2026

- Eighteen case workflows include terminal composition recovery and causal scenario feedback, with isolated fresh-workspace preparation and read-only source/result verification.
- The recovery package retains all 4,860 primary paths, exploratory admissible-target intervals, 1,449 refined midpoint paths, separate fixed-target sensitivity, continuous open-loop comparisons and complete failed/passed numerical audits.
- The scenario package retains all 440 primary episodes and 40 isolated serial outcomes, native/ordinary dynamics and gradients, all strict audit findings and targeted diagnostics.
- Published bacterial composition observations and their CC BY 4.0 source-data archive accompany a separately scoped prediction assessment. The external supplementary software archive is not redistributed; its source and required identity are documented.
- Source/result manifests preserve numerical payloads and original execution identities. Short numerical checks cover both supplied model families; no complete fresh campaign or clean-install claim is made. Manuscript drafts remain excluded.

## 0.5.0 — 24 October 2026

- Sixteen case workflows include adaptive two-species feedback under affinity mismatch and observation noise.
- The feedback study supplies the fixed protocol, response table, all 144 episode records, 1008 control intervals, three result figures and plot arrays, the full numerical audit with its nine retained flags, and all 58 retrospective final-interval diagnostics.
- Separate recorded-execution and current-release identities preserve the original result hashes. Module-description changes retain identical executable ASTs; portable interfaces are documented separately in the source manifest.
- Verification covers package identities, numerical payload preservation, terminal results, costs, a sensitivity check and a separate physical-amount integration. Manuscripts and external model matrices remain outside the public release.

## 0.4.0 — 23 October 2026

This version is published as a release snapshot of the research software. The release date identifies this software package; it does not date the start of the research.

- Fifteen Python simulation and analysis workflows cover moving-bound finite-barrier and differentiated KKT calculations, monocultures, microbial interactions, genome-scale communities, feed optimisation and neural surrogate models.
- The constrained biomass/composition study includes grouped datasets, five methods across twelve target cases and three seeds, all 180 policy records, JSON surrogate coefficients, direct-check records, sensitivity calculations and figure generation.
- Numerical tables, selected trajectories and attributed experimental observations are supplied with pinned requirements, command runners, software citation metadata, data dictionaries and verification instructions.
- Exact model dependencies are identified by case and SHA-256 hash. The 38 model-input paths are excluded pending source-specific distribution clarification; the input guide distinguishes self-contained table-based studies from calculations requiring these files.
- Documentation describes the mathematical problems and operating conditions directly. Source-record hashes remain available for relevant private implementation records; the distributed package requires no historical executable sources.
- The MIT Licence applies to author-owned source and documentation; experimental observations, external models and dependencies retain their own terms. Manuscript drafts, credentials and installed dependencies are excluded.

The release snapshot preserves the numerical equations, parameters and stored results. Documentary and source-record wording changes do not establish new numerical or biological validation.
