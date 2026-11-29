# Data

Datasets are never committed (`data/` is git-ignored): their licenses forbid redistribution,
and they are large. This file says how to get them.

## Synthetic (Steps 2–7, benchmarks)

```powershell
python tools/gen_synthetic.py --help
```

## nuScenes mini (Step 8)

10 driving scenes from Boston and Singapore: 6 cameras, 1 LiDAR, radar, with per-sensor
calibration and vehicle poses. License: CC BY-NC-SA 4.0 (non-commercial); you accept the
nuScenes Terms of Use yourself when you register.

1. Create an account at https://www.nuscenes.org/sign-up and confirm the e-mail.
2. Log in, open https://www.nuscenes.org/nuscenes#download and accept the Terms of Use.
3. Under **Full dataset (v1.0)**, download **Mini** (`v1.0-mini.tgz`, roughly 4 GB; check the
   size shown on the page). Either mirror (US or Asia) works.
4. Extract it into `data/nuscenes` (Windows 10+ ships `tar`):

   ```powershell
   New-Item -ItemType Directory -Force data\nuscenes
   tar -xzf $HOME\Downloads\v1.0-mini.tgz -C data\nuscenes
   ```

5. Check the layout; then the `.tgz` can be deleted:

   ```powershell
   Get-ChildItem data\nuscenes
   ```

   Expected: `maps`, `samples`, `sweeps`, `v1.0-mini` (the JSON tables: `sample.json`,
   `sample_data.json`, `calibrated_sensor.json`, `ego_pose.json`, ...).

6. Build the rigload manifest (2424 rows: 404 keyframes × 6 cameras) and the depth PNGs
   rendered from LiDAR (~40 MB, `data/nuscenes/rigload_depth/`), about 2 minutes:

   ```powershell
   python tools/nuscenes_manifest.py
   ```

7. Optional checks: `python tools/overlay.py` writes LiDAR-over-image overlays to
   `data/overlays/`; `tools/check_nuscenes_devkit.py` compares the projection with the
   official devkit (run it in a separate venv with `pip install nuscenes-devkit`).
