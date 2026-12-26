# Version map

**Run [V3](v3/) for the [offline demo](../README.md#run-the-synthetic-demo).** The folder name stayed the same when the GPU display, native code and later experiments arrived. Do not import two snapshots in the same Python process. They share a package name.

For a documented integration comparison, pin perception [6a9f57f] and twin [9ca42cc] together and read the [8 December test conditions](../docs/WP3_TWIN_CONTRACT_AND_QUICKSTART.md#L96-L102). They identify a rebuild reference. The exact installed binaries are uncertain.

The dates below come from the source history and [prototype folders](../prototypes/). The early versions were imported together on [23 November][b631114]. An import date does not identify each version’s first trial.

| Date in 2026 | Version and change | What followed or when to use it |
|---|---|---|
| 12 Nov | [Offline analysis](../prototypes/WP3-Offline-Analysis-2026-11-12/) · recording readers and projection | Basis for the wrist and height-map prototypes |
| 18 Nov | [Wrist only](../prototypes/WP3-One-Camera-2026-11-18/) and [height maps](../prototypes/WP3-Heightmap-2026-11-18/) · turn depth into surface patches | V1 added side checks. Keep these as baselines. |
| 23 Nov import | [V1](v1/) · colour suggests joins, a side camera can check them | V2 scores the whole layout. |
| 23 Nov import | [V2](v2/) · complete layouts and ambiguity | [Stationary replay](../VERIFICATION.md#replay-and-synthetic-checks). The next snapshot adds a view. |
| 23 Nov import | [V2 three-view](v2-three-view/) · optional second fixed camera | The handoff added replay and diagnostics. |
| 23 Nov import | [V2 handoff](v2-three-view-handoff/) · third-view evidence through replay and caching | Archive. V3 builds on the candidate. |
| 25 Nov | [V3][64180d0] · optional wider search over possible arrangements | V3.1 corrected tracking and frame handling. |
| 25–26 Nov | [V3.1][3c53676] · frame authority, timing and [bridge checks][633c177] | V3.2 addressed duplicate tracks and hidden blocks. |
| 26–27 Nov | [V3.2][6ab8080] · preserve occluded obstacles and refresh calibration. [CPU update][4f34efd] followed. | Later display features stayed in this source tree. |
| 1–3 Dec | [V4 display][5fc2074] · stitched camera views, [optional image labels][8c9d4d0] | Merged at [79fbb96]. The December hardening retained the geometry path. |
| 4 Dec | [Lab hardening][a12c2a4] · measured dimensions and board checks | Included in the 8 December reference. |
| 8 Dec | [Integration and V3.4][6a9f57f] · separate display process and optional estimation methods | Reference for message tests. The native path follows. |
| 8 Dec | [Tier C][429a704] · C++ image intake and pixel operations | Used in [10 December timing](../docs/RESULTS.md#camera-timing-and-scene-timing) before later changes. |
| 10 Dec | [V3.3 tag target][9fa5f16] · [timestamp pairing][5f3f410] and layered display | Later than the B2 timing, despite its date. |
| 11 Dec | [Camera health and recovery][c6962bc] · per-camera readiness and guard against a failed update | Source underneath this demo. No exact-revision live claim. |
| 11 Dec | [Alternative worker][f07e459] · overlapping updates from the 10 December branch | Kept as an option alongside the earlier worker. Choose one at a time. |
| 25 Dec | [Visitor setup](../SETUP.md) and [synthetic checker](../docs/evidence/check.py) · offline start and evidence | Use this checkout for the example. |
| 25 Dec | [Tower tracker](../docs/TOWER.md) · separate offline research on the 17 December recording | See [the failure cases](../docs/FAILURES.md). No replacement of the live tracker. |
| 26 Dec | [Worker integration](../docs/WORKERS.md) · camera health, timing and stale replies | The serial path is still the default. Use the offline checks before comparing workers. |
| 26 Dec | [Calibration simulator](../docs/RESULTS.md#how-an-extra-prediction-affects-the-score) · scored poses and failed trials | Try this separately from the live node. |

The V3.4 experiment name appears before the V3.3 lab tag in commit order. Use the [changelog](../CHANGELOG.md) and the hashes when reconstructing a build.

[6a9f57f]: https://github.com/erfrifrung/engr7001-perception/commit/6a9f57f8c1d3e7f385016ea761388f9021059327
[9ca42cc]: https://github.com/erfrifrung/engr7001-digital-twin/commit/9ca42cc9ced5f66c76591c2b97e30781731bad2a
[b631114]: https://github.com/erfrifrung/engr7001-perception/commit/b631114b738de30f81c93d49692e715ccac5938c
[64180d0]: https://github.com/erfrifrung/engr7001-perception/commit/64180d07cf4a732eb1dc8241e48c7418805ae13a
[3c53676]: https://github.com/erfrifrung/engr7001-perception/commit/3c5367687a9a867b3a7cd3636b0651ee90217ae1
[633c177]: https://github.com/erfrifrung/engr7001-perception/commit/633c177edccc3375e5369081f63c478131b3f7d9
[6ab8080]: https://github.com/erfrifrung/engr7001-perception/commit/6ab808074766149bf8103a20e91eae7c099495c3
[4f34efd]: https://github.com/erfrifrung/engr7001-perception/commit/4f34efddfab7cc07a5d15b61e8d3763e97f95551
[5fc2074]: https://github.com/erfrifrung/engr7001-perception/commit/5fc207405dd4fcebdfa522cf4ae1e211c87b14ec
[8c9d4d0]: https://github.com/erfrifrung/engr7001-perception/commit/8c9d4d05a4bf5f4140568fe85c8ae5eee602808d
[79fbb96]: https://github.com/erfrifrung/engr7001-perception/commit/79fbb96590454678725a27381d30d0cc949c930d
[a12c2a4]: https://github.com/erfrifrung/engr7001-perception/commit/a12c2a4538307509870a423966fbb1ad67cf81ed
[429a704]: https://github.com/erfrifrung/engr7001-perception/commit/429a704514279cc6992960bbfc558e7d7fcdad6e
[9fa5f16]: https://github.com/erfrifrung/engr7001-perception/commit/9fa5f16c92009567f9d7adf861ecaf353d383914
[5f3f410]: https://github.com/erfrifrung/engr7001-perception/commit/5f3f410f78bc62c0ba8f2b908f3e9fb5339df786
[c6962bc]: https://github.com/erfrifrung/engr7001-perception/commit/c6962bc3f1c3c776da107e67f79b3da676825c0f
[f07e459]: https://github.com/erfrifrung/engr7001-perception/commit/f07e45972d562db964badefdf254459da5c77f8c
