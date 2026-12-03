# Portfolio and viva pack (WP3, 3 Dec 2026)

Four submission artefacts written from the git and pull-request history of `engr7001-perception` (`v4-gpu-twin-v6` @ `308f663`, open PRs #3–#5) and `engr7001-digital-twin` (`main` @ `739d23a`, open PRs #1–#6).

| File | What it is for |
|---|---|
| [REQUIREMENTS_MATRIX.md](REQUIREMENTS_MATRIX.md) | Numbered stakeholder and technical requirements, each mapped to a verification method, the evidence so far and an honest status |
| [DECISION_LOG_25NOV_3DEC.md](DECISION_LOG_25NOV_3DEC.md) | Dated first-person trade-off log: decision, alternatives, numbers, outcome and team impact |
| [DISCREPANCY_CASE_STUDY_2DEC.md](DISCREPANCY_CASE_STUDY_2DEC.md) | Post-mortem of "0 wrong / 168 synthetic scenes" vs the ~7 cm wrist-camera shift on the real arm, and the 4 Dec validation plan |
| [ETHICS_PRIVACY_SECURITY_SAFETY.md](ETHICS_PRIVACY_SECURITY_SAFETY.md) | UK GDPR handling of lab footage, ROS 2 domain 67 threat model, ISO 10218 / ISO/TS 15066 / IEC 60825-1 / AGPL-3.0 table |

## Checking the citations

Every `P@sha:path:line` and `T@sha:path:line` citation, and every bare commit SHA, can be checked against git:

```bash
# from the perception repo root, with engr7001-digital-twin cloned next to it and its PR branches fetched
git -C ../engr7001-digital-twin fetch origin 'refs/heads/*:refs/remotes/origin/*'
python3 docs/portfolio_pack/check_citations.py
python3 -m pytest -q docs/portfolio_pack/test_check_citations.py
```

The checker confirms that each commit, file and line range exists. It does not check that a line says what the text claims; that was checked by hand when the pack was written.

## Things a reader should know

- Nothing here was measured on 3 Dec. The 4 Dec caliper trials are a plan, not a result.
- Thresholds called *provisional* come from the unsigned interface spec (`P@308f663:versions/v3/docs/INTERFACE_SPEC_V1.md:88`).
- The brief's term `uncertain_id` corresponds to `identity_ambiguous` in the code.
