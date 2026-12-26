# Changelog

The [version map](versions/README.md) explains which snapshot to run. The [results](docs/RESULTS.md) give the dates and conditions of the experiments. Earlier entries link to the [original source revisions](https://github.com/erfrifrung/engr7001-perception/commits/review-publication/).

## 26 December 2026 · Visitor guide and offline checks

- Combined the [camera checks](versions/v3/tests/test_ingest_health_11dec.py) with the [optional worker](docs/WORKERS.md). A missing timestamp or an old depth image can now stop an asynchronous result reaching the twin.
- Included the [calibration simulator](docs/RESULTS.md#how-an-extra-prediction-affects-the-score). Its score now counts extra poses and rejects repeated successes for the same trial.
- Added the [demo](README.md#run-the-synthetic-demo), its [saved outputs](docs/evidence/synthetic.csv), [C++ checks](docs/CPP.md) and [Ubuntu workflow](.github/workflows/offline.yml). The example runs without a robot or a ROS installation.
- Added a [three-camera preview](README.md) and the [full replay](docs/TOWER.md). The last placement stays unconfirmed.
- Compared a [recorded tower move](docs/TOWER.md) with the separate simulation results. The [failure notes](docs/FAILURES.md) show what happens when the tracker loses sight of a lifted block.
- Added a [handoff check](docs/TEAMMATES.md#when-one-block-loses-a-side-view) for a change in which blocks can be used as targets.
- Replaced fixed addresses in the [archived launcher](integration/twin_v5_files/twin.sh) and made [optional software paths](versions/v3/scripts/prepare_yoloe_rocm.py) local to the machine.
- Kept the [original portfolio record](docs/portfolio_pack/ETHICS_PRIVACY_SECURITY_SAFETY.md) linked to its dated revision.

## 11 December 2026

- [bf6c8d1] and [bd1e7c9] added optional policy, display and worker changes. [c6962bc] added camera readiness and recovery checks.

## 8–10 December 2026

- 10 Dec · [5f3f410] chose fixed frames nearest the wrist timestamp. [9fa5f16] added the layered cloud process and intake status.
- 8 Dec · [de9c705] separated the point-cloud process. [6cbca23] added verification and clock fixes. [6a9f57f] added optional estimation experiments. [429a704] introduced native processing and shared-memory intake.

## 1–4 December 2026

- 4 Dec · [a12c2a4] hardened live acquisition, board registration and dimension reporting.
- 3 Dec · [79fbb96] merged the V4 changes with the earlier work.
- 1–2 Dec · [5fc2074] combined camera views. [308f663] and [8c9d4d0] introduced and refined optional image-model support.

## 23–27 November 2026

- 26–27 Nov · [633c177] integrated the twin bridge. [6ab8080] and [4f34efd] changed tracking, calibration and CPU processing.
- 25 Nov · [64180d0] imported V3. [3c53676] revised frame handling and tracker defaults.
- 23 Nov · [b631114] imported the earlier code, [4ee2522] added the recorded example and [026f1d3] logged replay checks and failures.

[bf6c8d1]: https://github.com/erfrifrung/engr7001-perception/commit/bf6c8d181cb630c24de7c749f5d3df4fe2079eed
[bd1e7c9]: https://github.com/erfrifrung/engr7001-perception/commit/bd1e7c912a57995e3e81f1261b5b11f79aba82d4
[c6962bc]: https://github.com/erfrifrung/engr7001-perception/commit/c6962bc3f1c3c776da107e67f79b3da676825c0f
[5f3f410]: https://github.com/erfrifrung/engr7001-perception/commit/5f3f410f78bc62c0ba8f2b908f3e9fb5339df786
[9fa5f16]: https://github.com/erfrifrung/engr7001-perception/commit/9fa5f16c92009567f9d7adf861ecaf353d383914
[de9c705]: https://github.com/erfrifrung/engr7001-perception/commit/de9c70500b3f3ab8804a3f0d2ad13a40f0f0ed65
[6cbca23]: https://github.com/erfrifrung/engr7001-perception/commit/6cbca232f1074f57c523a2222645f43899cd474a
[6a9f57f]: https://github.com/erfrifrung/engr7001-perception/commit/6a9f57f8c1d3e7f385016ea761388f9021059327
[429a704]: https://github.com/erfrifrung/engr7001-perception/commit/429a704514279cc6992960bbfc558e7d7fcdad6e
[a12c2a4]: https://github.com/erfrifrung/engr7001-perception/commit/a12c2a4538307509870a423966fbb1ad67cf81ed
[79fbb96]: https://github.com/erfrifrung/engr7001-perception/commit/79fbb96590454678725a27381d30d0cc949c930d
[5fc2074]: https://github.com/erfrifrung/engr7001-perception/commit/5fc207405dd4fcebdfa522cf4ae1e211c87b14ec
[308f663]: https://github.com/erfrifrung/engr7001-perception/commit/308f663ab3377d739ed68fb88faa2e47f7501e21
[8c9d4d0]: https://github.com/erfrifrung/engr7001-perception/commit/8c9d4d05a4bf5f4140568fe85c8ae5eee602808d
[633c177]: https://github.com/erfrifrung/engr7001-perception/commit/633c177edccc3375e5369081f63c478131b3f7d9
[6ab8080]: https://github.com/erfrifrung/engr7001-perception/commit/6ab808074766149bf8103a20e91eae7c099495c3
[4f34efd]: https://github.com/erfrifrung/engr7001-perception/commit/4f34efddfab7cc07a5d15b61e8d3763e97f95551
[64180d0]: https://github.com/erfrifrung/engr7001-perception/commit/64180d07cf4a732eb1dc8241e48c7418805ae13a
[3c53676]: https://github.com/erfrifrung/engr7001-perception/commit/3c5367687a9a867b3a7cd3636b0651ee90217ae1
[b631114]: https://github.com/erfrifrung/engr7001-perception/commit/b631114b738de30f81c93d49692e715ccac5938c
[4ee2522]: https://github.com/erfrifrung/engr7001-perception/commit/4ee2522bdfd72d8dd57dbdcf126a95ec8a1439d6
[026f1d3]: https://github.com/erfrifrung/engr7001-perception/commit/026f1d3a7e2f5cee45a2f29a0c9fc98c54f8b2f9
