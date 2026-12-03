# Ground-truth jig and A4 template

Physical ground truth for printed-block perception trials: 75 × 25 × 15 mm blocks and 45 mm cubes,
at 0/5/10/15 mm offsets and 0/30/45/60/90° yaw.

| Output (`outputs/`) | Use |
|---|---|
| `ground_truth_template_A4_1to1.pdf` | Print at **100 % / actual size** (no fit-to-page). Caliper-check both 100.0 mm rulers. Needs no workshop or printer lead time. |
| `jenga_stop_jig_75x25x15.stl` | Combined stop jig (18 pockets, L-datum, 3 xArm TCP divots), 303 × 311 mm: CNC or a large-format printer. |
| `..._plateA_jenga.stl`, `..._plateB_cube.stl` | The same stations split onto two plates that fit a 250 mm FDM bed. |
| `jig_workshop_drawing.svg` / `.pdf` | A3 BS 8888-style drawing of the combined jig (first angle, datums A/B/C, feature table). |
| `ground_truth_stations.csv` | Nominal block pose of every outline and pocket, per frame. |
| `JIG_UNCERTAINTY.md` | Tolerance budget behind `score_trials.py`'s `uncertainty_mm` column. |

```bash
pip install -r requirements.txt          # reportlab (+ pypdf, pytest for tests)
python generate_ground_truth_jig.py      # rewrites outputs/ deterministically
python -m pytest -q .                    # manifold/volume/dimension/scale tests
python score_trials.py --trials trials.csv --ruler-x-mm 100.02 --ruler-y-mm 99.97
```

`trials.csv` needs `trial_id, station_id, est_x_mm, est_y_mm[, est_yaw_deg][, method]`, with the estimate
already in the station's frame: the checkerboard centre on paper, or the L-datum corner on the jig.
