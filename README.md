# HW1: 3D Scene Reconstruction

![RGB-D scene reconstruction](media/reconstruction.gif)

RGB-D reconstruction with depth unprojection, RANSAC and ICP. The animation
shows the recorded images, reconstructed map and estimated trajectory.

Mean position error: **0.059 m** on the first floor and **0.303 m** on the second
floor. A custom ICP solver and its comparison are included in the report.

[Report](report.pdf) and [video](media/reconstruction.mp4).

## Run

On Ubuntu, install the system dependencies and create the Python environment:

```bash
sudo apt-get install -y python3-venv python3-pip libgl1 libegl1 libegl-mesa0 libopengl0 libgomp1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reconstruction.txt
python scripts/prepare_downloads.py
python tests/run_validation.py
python api.py declare --name floor1 --data-dir eval/first_floor/first_floor --floor 1
```

Set the label and `PREDICTION` in `experiments/floor1/floor1.ttl` to record the
hypothesis before running:

```bash
python reconstruct.py --experiment experiments/floor1 --voxel-size 0.05 --seed 0 --no-vis
```

New scene capture also requires Habitat-Sim and Replica.
