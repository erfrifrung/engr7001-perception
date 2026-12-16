# WP3 lab handoff · 16 December 2026

This branch provides setup tools and instructions for the Ubuntu 24.04 lab PC. The owner supplies the private ZIP separately. Existing files inherited from [main](https://github.com/erfrifrung/engr7001-perception/tree/79fbb96590454678725a27381d30d0cc949c930d) are historical context. Use the private kit for the current lab review.

## First ten minutes

1. Download the individual file `WP3-Lab-Kit-20261216.zip` from the owner's Drive to Downloads. Keep it outside Git. Use a new terminal with no active Python environment or ROS overlay.
2. From a fresh directory run the following. The installer checks the pinned digest and each file. It refuses to overwrite an existing destination.

```bash
git clone --depth 1 --single-branch -b lab/claude-handoff-20261216 https://github.com/erfrifrung/engr7001-perception.git wp3-handoff
cd wp3-handoff
bash lab.sh unpack
bash lab.sh doctor
```

3. Open [CLAUDE.md](CLAUDE.md) and the extracted START.md together. The doctor checks Jazzy, build tools and storage plugins. Resolve any missing dependency with the lab operator. No package installation or network access is required by the setup scripts.
4. Run the offline checks below. The second command requires Jazzy and generates a small synthetic fixture locally. It never starts the robot or a live camera.

```bash
cd "$HOME/WP3-Lab-20261216"
bash verify.sh
bash prepare-bridge.sh
```

If Chrome saved a duplicate filename, pass its quoted path after `bash lab.sh unpack`. If the ZIP fails verification, download the original individual file again. Do not bypass the digest. After extraction, repeat `bash verify.sh` directly. Leave prior results intact.

## After practice

Read the field card and the bridge README. Start with the existing lab system unchanged. Compare a baseline trial against a passive, no-RViz observation only with the operator's agreement. [Claude review steps and troubleshooting](CLAUDE.md) cover the sequence. The [separate twin](https://github.com/erfrifrung/engr7001-digital-twin/tree/739d23add47f0c1da6504a1dcdfd18e3f08e2026) has its own deployment procedure.

Keep recordings, calibration, private code, prompts, reports and machine details off this public branch. This handoff does not modify main, authorize hardware operation or certify the lab installation.
