# Documentation map

Run the [striped block example](../README.md#run-the-synthetic-demo), then [follow a block](HOW_IT_WORKS.md) from a camera image to the twin. The [results guide](RESULTS.md) gives the test conditions for each measurement.

## Orientation

- [Project overview](../README.md) · Lab results and six ways to separate touching blocks.
- [Versions](../versions/README.md) · Which folder to run.
- [How it works](HOW_IT_WORKS.md) · One block from depth picture to obstacle.
- [C++](CPP.md) · Build the extension and check what ran.
- [Results](RESULTS.md) · Compare the six methods and check lab timings.
- [Calibration simulation](RESULTS.md#how-an-extra-prediction-affects-the-score) · How to run a small example and check the score.
- [Tower tracker](TOWER.md) · Trace a hidden withdrawal on one recorded game.
- [What failed](FAILURES.md) · Missed gaps, double counting and missing depth.
- [Evidence files](evidence/README.md) · Recount the case-by-case results.
- [For the twin and controls teams](TEAMMATES.md) · Which timestamps and validity fields matter.
- [History](HISTORY.md) · Why methods changed and which experiments stayed offline.
- [Changelog](../CHANGELOG.md) · Selected source revisions in date order.
- [Setup](../SETUP.md) · Earlier comparisons, ROS setup and replay.
- [Inventory](../INVENTORY.md) · Source provenance, sharing and credits.
- [Verification](../VERIFICATION.md) · November replay and display tests.
- [Iterations](ITERATIONS.md) · Early images, controlled occlusion and solver coverage.
- [V3 notes](../versions/v3/README.md) · November changes to detection and tracking.

## Running and connecting the system

- [Integration quickstart](WP3_TWIN_CONTRACT_AND_QUICKSTART.md) · 8 December message contract and WSL verification.
- [Requirements verification](WP3_REQUIREMENTS_VERIFICATION_8DEC.md) · Simulations, replay and ROS checks by requirement.
- [Native processing runbook](TIER_C_CPP_30HZ_RUNBOOK.md) · “Tier C” means the native receiver and acceleration configuration. The title names a rate goal.
- [Choosing a worker](WORKERS.md) · When a late result gets dropped and what to test offline.
- [Layered cloud](LAYERED_CLOUD_RUNBOOK.md) · Refresh the working area more often than the background.
- [11 December speed experiments](../versions/v3/docs/SPEEDUP_LEVERS_11DEC.md) · Five optional changes measured in a virtual machine.
- [Lab runbook](../versions/v3/docs/LAB_RUNBOOK.md) · Historical calibration and session procedure.
- [Interface draft](../versions/v3/docs/INTERFACE_SPEC_V1.md) · Message fields, validity and proposed tolerances.
- [Fault matrix](../versions/v3/docs/FAULT_MATRIX.md) · Expected responses to missing or faulty inputs.
- [Thursday predictions](../versions/v3/docs/THURSDAY_PREDICTIONS.md) · Compare forecasts with measurements from 26 November.
- [Calibration and angle checks](../versions/v3/docs/ASTRA_AUDIT_REPORT.md) · Tests designed to break calibration, angle handling and obstacle geometry.
- [Chamfer proposal](../versions/v3/docs/CHAMFER_PROPOSAL.md) · Would bevelling a block edge make contact easier to see?

## Methods, decisions and test equipment

- [Interface and science index](icd_and_science/README.md) · Earlier source revisions and instructions for checking citations.
- [Interface control document](icd_and_science/ICD_WP3_TWIN_CONTROL.md) · Frames, clocks, topics and responsibility at the handoff.
- [Concept comparison](icd_and_science/CONCEPT_DECISION_MATRIX.md) · Trade-offs and assumptions behind the choices.
- [Depth noise](icd_and_science/figures/fig1_sigma_z.pdf) · Modelled depth spread.
- [Oblique view](icd_and_science/figures/fig2_oblique_plane_bias.pdf) · How viewing angle can affect a plane fit.
- [Wrist lever arm](icd_and_science/figures/fig3_wrist_fk_lever_arm.pdf) · Position sensitivity to a rotation.
- [Board projection](icd_and_science/figures/fig4_board_plane_projection.pdf) · Error from using the wrong plane.
- [Portfolio index](portfolio_pack/README.md) · How the dated evidence is organised.
- [Decision log](portfolio_pack/DECISION_LOG_25NOV_3DEC.md) · Alternatives tried and reverted.
- [2 December discrepancy](portfolio_pack/DISCREPANCY_CASE_STUDY_2DEC.md) · Why moving the wrist shifted the displayed blocks.
- [Ethics and privacy](portfolio_pack/ETHICS_PRIVACY_SECURITY_SAFETY.md) · Data handling, attribution and lab considerations.
- [Requirements matrix](portfolio_pack/REQUIREMENTS_MATRIX.md) · Proposed tests, evidence and gaps.
- [Integration audit](../audit/CROSS_PR_AUDIT.md) · Conflicting assumptions across components.
- [Pre-lab checklist](../audit/PRE_LAB_AUDIT_CHECKLIST.md) · Checks arising from that audit.
- [Simulated risks](../audit/mc_results/MONTE_CARLO_RESULTS.md) · Sensitivity to board height, missing views and angle wrap.
- [Jig guide](../versions/v3/tools/ground_truth_jig/README.md) · Proposed physical reference and scoring.
- [Uncertainty budget](../versions/v3/tools/ground_truth_jig/outputs/JIG_UNCERTAINTY.md) · Contributions to reference error.
- [Scale template](../versions/v3/tools/ground_truth_jig/outputs/ground_truth_template_A4_1to1.pdf) · Proposed A4 reference layout.
- [Workshop drawing](../versions/v3/tools/ground_truth_jig/outputs/jig_workshop_drawing.pdf) · Jig dimensions.
- [8 December evidence files](verification_8dec/) · Machine-readable comparisons and timing tables.
- [Research page source](wp3_research_site/index.html) · Standalone HTML for the optional V3.4 experiments.
