<!-- Copy of the Claude Doc https://claude.ai/artifact/H8t5SX1Ybru86tNTULFEnN as of 2026-12-12. Pilot numbers come from runs at commit ad885e3; re-run with sim_gym/procedural/run_batch.py. -->
# Jenga sim gym vs procedural scene gym: design comparison

2026-12-12

## Recommendation

Build B (procedural scene gym) first, then a slim A (Jenga physics gym) that consumes B's error tables. B is already scaffolded on the perception branch and runs end to end; A needs an xArm6 model, contact tuning and a new GPU renderer before it gives its first number.

- **B answers "where does WP3 fail, and how badly?"** It reuses what exists: the P2 D435 sensor model, the 4 Dec calibrated camera poses and the unmodified WP3 epoch. It costs about 1.6 CPU-seconds per scene, so 20,000 scenes plus 2,000 clips fit in one unattended Colab session. It does not need the A100.
- **A answers "does that error make a grasp fail or the tower fall?"** That is the ROI number B cannot give. Spend the A100 hours here, because physics with thousands of parallel environments is what the GPU is for.
- **How they combine:** A-lite first injects B's measured WP3 error distributions (per condition) into a MuJoCo Warp grasp/tower sim with no rendering. Only if that shows perception error matters for grasp success, build A-full: render depth from the physics state, pass it through the same P2 sensor stage and run WP3 in the loop, perfect perception vs WP3.
- **Token cost order:** B (done today) < A-lite (about 1 to 2 sessions) < A-full (about 2 to 4 sessions) < VLA baselines (2+ sessions plus fine-tuning). These are estimates.

## Comparison of A and B

B measures perception against ground truth; A measures task outcome. They share the sensor stage and WP3, so B's code is not thrown away when A arrives.

|  | B: procedural scene gym | A: Jenga physics gym |
| --- | --- | --- |
| Question it answers | Which conditions make WP3 miss, hallucinate or mislocate blocks, and by how much | Grasp success and tower-fall rate with WP3 vs perfect perception |
| Scenes | Random static layouts (scatter, flush clusters, stacks, towers up to 18 layers) and 10-frame clips (slide, pick with hand) | Physics rollouts of scripted or MoveIt-style picks on a live tower |
| Metrics | Miss, phantom, XY/yaw/z-top error, failure rate per factor with 95% CI | Grasp success, tower falls, pick-to-place error, cycle time |
| Physics | None (poses are sampled) | Contact, friction, mass, gripper (wood friction and mass ASSUMED) |
| Renderer | Existing numpy ray-caster in P2 (upright boxes only) | New GPU ray-tracer for arbitrary poses, then the same P2 sensor stage |
| Build state | Scaffolded and running (this branch) | Not started; needs xArm6 MJCF (none in MuJoCo Menagerie) |
| Build effort (tokens) | Done today in one session | A-lite 1-2 sessions, A-full 2-4 more (estimate) |
| Compute per campaign | \~1.6 CPU-s per scene; 20k scenes + 2k clips about 1.5-2 h on a 12-core runtime (measured here on 4 cores, scaled) | A-lite 5-20 A100 h per sweep; A-full 20-60 A100 h, WP3 on CPU becomes the bottleneck (estimates) |
| Uses the A100 | No | Yes |
| Main sim-to-real risks | P2 noise biased low 19-25%, stereo shadows 55-73% too narrow on oblique cameras, oblique bias unvalidated, flat-shaded RGB, stale poses | All of B's, plus contact physics: tower stability is very sensitive to friction and block tolerances |
| What it can't do | Tilted, leaning or falling blocks; grasp outcome | Fast broad sweeps of perception conditions (each sample costs a rollout) |

Both gyms rank conditions more reliably than they give absolute rates. Anchor the top findings on real data: the 2 Dec replay (Gym 1) for perception, and a handful of real grasps for A.

## Pilot results (simulated, small samples)

In clean conditions WP3 poses exposed Jenga blocks at 0.22 mm median XY error; the failures that remain come from flush clusters, hands and camera loss, not from sensor noise. These pilot runs used 4 CPU cores in about 15 minutes at commit `ad885e3`. They are SIMULATED and too small for the report; the Colab campaigns are 50x larger.

| Campaign | Frames | Fully correct | Per-block recall | Matched XY median |
| --- | --- | --- | --- | --- |
| Clean reference: Jenga, no perturbations, 3 cameras | 160 static | 64% | 76% | 0.22 mm |
| Randomised Jenga, all factors | 400 static | 27% | 58% | 1.77 mm |
| Randomised Jenga clips (slide, pick with hand) | 400 frames of 40 clips | 46% | 80% | 1.52 mm |
| All shapes (Jenga, 45 mm cubes, mixed boxes) | 200 static | 27% | 51% | 1.70 mm |

What the randomised Jenga run points at (static, n = 400):

- **Hands and gripper:** with any occluder, 92-97% of scenes fail and block recall drops to 43-55%, against 54% failing and 67% recall with none.
- **Flush clusters:** block recall 21% (23% even when clean). Most are abstentions, which is the designed behaviour for seamless pairs, but it means touching blocks are rarely posed.
- **Calibration rotation:** 1.0 deg RMS fails 92% of scenes against 66% at zero; 0.1-0.5 deg moves the rate little.
- **Camera loss:** side cameras only fail 80% static and 98% of clip frames; wrist-only is no worse than all three.
- **Sensor noise x2 and the oblique-bias variant** do not make things worse (noise x1 fails 77%, x2 68%; oblique bias as built 72%, zero 74%; within sampling noise). Geometry and occlusion dominate, not depth noise.
- **Shape-agnostic gap:** with the `printed_jenga` preset, recall is 16% on 45 mm cubes and 12% on mixed boxes against about 63% on Jenga blocks.
- Phantoms are rare: 8 in 400 scenes.

Re-run any line with `python -m sim_gym.procedural.run_batch` (commands and seeds in each run's `manifest.json`), then `summarize`.

## Simulator choice for A

Use MuJoCo Warp for A. It runs on plain CUDA (no Vulkan, no RT cores), has a GPU batch renderer and an official Colab tutorial, and the project's grasp-tolerance notebook already uses MuJoCo. Versions were checked on 12 Dec 2026.

| Option | Version checked | Fit for Colab A100 | Blocker or risk |
| --- | --- | --- | --- |
| [MuJoCo Warp](https://pypi.org/project/mujoco-warp/) | 4.1.0 (1 Dec 2026) | Good: CUDA only, Colab tutorial exists | No xArm6 in [Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (only xArm7, Lite 6): convert the xArm6 URDF. Depth output of the batch renderer is not documented on PyPI: check in the first cell |
| [ManiSkill3](https://pypi.org/project/mani-skill/) | 3.0.1 (21 Apr 2026) | Unverified: SAPIEN needs Vulkan, which Colab may not expose | No xArm6 agent listed; strong GPU-parallel RGB-D if Vulkan works |
| [Isaac Lab](https://docs.nvidia.com/isaaclab/references/release-notes) | 3.0 beta 2 patch 1 on Isaac Sim 6.0.1 | Poor: RTX rendering needs RT cores (A100 has none); no Colab path in the notes | Kit-less Newton Warp renderer is still beta |
| [Genesis World](https://pypi.org/project/genesis-world/1.1.1/) | 1.4.6 listed (1.1.1 page, 9 Jun 2026) | Possible | Young API, rendering backends (Nyx, Luisa, pyrender) less proven for depth sensors |

First A-lite task: a 5-minute Colab check that MuJoCo Warp renders depth for 3 cameras at 848x480 and that a 3-block stack stays still for 10 s with ASSUMED wood friction 0.4-0.6. If the stack drifts, tune contact (elliptic cones, noslip) before anything else.

## Plan

Each step ends with a file you bring back in one short message; nothing needs chat while it runs. Compute figures are estimates except step 1, which is scaled from the pilot.

1. **Run B campaigns (you, unattended, 0 tokens).** Open `sim_gym/colab/procedural_scene_gym.ipynb`, Run all. Default campaigns: J1 Jenga 20,000 scenes + 2,000 clips, J2 clean reference 2,000 + 200, S1 shape-agnostic 5,000 (cubes and mixed boxes). About 2-4 h on a CPU High-RAM runtime; an A100 runtime works too but the GPU idles. Output: Drive `ENGR7001/sim_gym_runs/ALL_SUMMARIES.md`.
2. **Read B's top failure conditions (1 short session).** Pick the 3 worst factor levels, replay 5 scenes each, and check whether the same condition appears in the 2 Dec real replay (Gym 1). Only conditions seen in both go in the report as findings.
3. **A-lite: physics with injected perception error (1-2 sessions, 5-20 A100 h).** MuJoCo Warp, xArm6 MJCF from the xArm URDF, parallel-jaw gripper, scripted top-down pick of a block from a tower or table. Perception enters as noise drawn from B's per-condition XY/yaw/z error tables. Output: grasp success and tower-fall rate vs perception condition.
4. **A-full: WP3 in the loop (2-4 sessions, 20-60 A100 h).** Render depth from the MuJoCo state for the 3 calibrated cameras, apply the P2 sensor stage, run WP3, act on its poses. Compare perfect perception vs WP3. Build only if step 3 shows the B-level errors change grasp success.
5. **Optional VLA baseline (2+ sessions, 20-50 A100 h per model).** SmolVLA or OpenVLA-OFT fine-tuned on A-full demos, evaluated on the same seeds. Not needed for the WP3 question.

Shared pieces stay shared: the scene sampler, the P2 sensor stage, WP3 and the scorer are the same code in B and A. A-full only swaps the renderer (numpy ray-caster for MuJoCo Warp) and adds physics, which also lifts B's upright-boxes limit.

## What was built

The B gym lives in `sim_gym/` on erfrifrung/engr7001-perception branch `claude/project-thread-npdamx`, on top of `backup/home-pc-11dec-study-results` (which holds the P2 sensor model). Nothing under `versions/v3/` (WP3) or `study/` changed; the gym only imports them. Set `WP3_ROOT` to test another WP3 checkout, such as the lab branch.

| File | Role |
| --- | --- |
| `procedural/scene_gen.py` | Deterministic sampler: 4 static families, 2 clip families, 15 factors, `--overrides` to fix levels per campaign |
| `procedural/rigs.py` | 4 Dec board-calibration poses (STALE) or the P2 study poses; recorded 2 Dec intrinsics |
| `procedural/evaluate.py` | P2 render, photometric and calibration perturbation, WP3 epoch, top-face visibility, matching and fail modes |
| `procedural/run_batch.py` | Sharded, resumable, multi-process runner; `manifest.json`; `--replay ID` saves images |
| `procedural/summarize.py` | `SUMMARY.md` and CSVs: failure rate per factor level with Wilson 95% CI |
| `colab/procedural_scene_gym.ipynb` | Unattended Colab run of the 3 default campaigns to Drive |
| `tests/test_procedural_gym.py` | 36 offline checks in about 2 s, including one clean Jenga scene through WP3 |
| `procedural/data/calib_4dec_board_tf_STALE.json` | Copied from the twin repo recovery folder, provenance in `rigs.py` |

Traceability: each run writes the commit, WP3 config hash, P2 fit file hash, seeds, overrides and library versions to `manifest.json`. Every scene is a pure function of (campaign seed, index), so any row can be re-rendered.

Limits to state with any number:

- Renderer draws upright boxes only (yaw, no tilt or fall) with flat-shaded RGB; no IR texture or albedo effects.
- Hands, forearm and gripper are boxes with ASSUMED sizes.
- Pass thresholds 5 mm XY, 5 deg yaw, 5 mm top height are ASSUMED until grasp tolerance is measured (A-lite gives it).
- A block counts as detectable when at least half its top face is visible to one camera; WP3 may legitimately abstain on some of these (flush pairs, ambiguous clusters).

## Sources

- [MuJoCo Warp on PyPI](https://pypi.org/project/mujoco-warp/) (4.1.0) and [README](https://raw.githubusercontent.com/google-deepmind/mujoco_warp/main/README.md)
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (UFACTORY models: xArm7, Lite 6)
- [ManiSkill3 on PyPI](https://pypi.org/project/mani-skill/) (3.0.1)
- [Isaac Lab release notes](https://docs.nvidia.com/isaaclab/references/release-notes) (3.0 beta 2, Isaac Sim 6.0.1)
- [Genesis World on PyPI](https://pypi.org/project/genesis-world/1.1.1/)
- [Colab GPU pricing notes](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/) (A100 80GB about 7.5 compute units per hour)
- Project files: `study/sensor_model_p2.py`, `study/P2_AUDIT.md`, `study/build_sheet_chain.py` (branch `backup/home-pc-11dec-study-results`); 4 Dec board calibration from the twin repo recovery folder.
