# Pilot runs, 12 Dec 2026 (SIMULATED)

Run on a 4-core cloud VM at commit ad885e3. Each folder holds the manifest (exact command, seeds, overrides,
config hashes), SUMMARY.md, summary_by_factor.csv and rows_all.csv. Re-create any folder with the `command` in its
manifest.json, then `python -m sim_gym.procedural.summarize --out <dir>`.

| Folder | What |
|---|---|
| P3_clean_seed14 | 160 static Jenga scenes, no perturbations, 3 cameras |
| P1_jenga_seed12 | 400 static + 40 clips (10 frames), Jenga blocks, all other factors random |
| P2_full_seed13 | 200 static, all factors random including cubes and mixed boxes |
