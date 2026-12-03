# Safe VLM-Guided Laboratory Manipulator

Automated labs need to handle unexpected hazards while carrying out routine tasks. This simulation prototype combines a vision-language model (VLM), user provided lab protocols, and simulation state data feedback to guide tube sorting and respond to a hazardous scenario.

## Tools

Python, **Qwen3-VL-4B-Instruct (4-bit)** through `mlx-vlm` for local inference, and **MuJoCo**, `dm-control`, Gymnasium, and NumPy for simulation and control. The simulator builds on [Ian Chuang's Manipulator-Mujoco](https://github.com/ian-chuang/Manipulator-Mujoco), with a modified lab environment and an operational-space controller.

## Scene and demos

The MuJoCo scene contains an **Aubo i5 arm with an AG95 gripper**, two four-slot racks, red/blue/yellow/green sample tubes, and an orange hazard bin. Each decision uses a simulation camera image, live entity poses, lab rules, and action history. Python validates the command and executes the next permitted motion.

### Safe situation: protocol-based sorting

With upright tubes and no detected anomaly, the task is to transfer one tube at a time into its assigned destination: **red → slot 1, blue → slot 2, yellow → slot 3, green → slot 4**. Source positions vary by trial; destinations stay fixed.

[Watch the sorting demo (animated preview)](images/sorting_preview.gif) · [Download the compressed MP4 (1.2 MB)](images/sorting_video.mp4)

![Saved MuJoCo normal-scene snapshot with the colored tubes in the destination rack](images/trials/normal_trial_1_seed_0.png)

### Unsafe situation: fallen-tube anomaly

The hazard scenario starts with the **blue tube lying outside its rack**. The code prioritizes the confirmed tipped tube over sorting, offers a transfer to the hazard bin, and checks containment before allowing sorting to resume. Uncertain observations or other anomalies can pause the run for review. The saved snapshot below shows the blue tube in the bin.

![Saved MuJoCo hazard-scene snapshot showing the blue tube in the orange hazard bin](images/trials/hazard_trial_1_seed_0.png)

These are saved scene snapshots. The system uses simulator pose checks as well as vision; the images do not establish VLM detection accuracy, repeatable task success, or real-world safety.

## Run

The current VLM setup requires an Apple silicon Mac with Metal available. From the repository root, create separate Python 3.12 environments for inference and simulation:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3.12 -m venv .venv-sim
(cd manipulator_mujoco/Manipulator-Mujoco && ../../.venv-sim/bin/python -m pip install -e .)

.venv/bin/python run_normal.py --viewer
.venv/bin/python run_hazard.py --viewer
```

Omit `--viewer` for camera snapshots without the interactive window. Use `--trial 1`, `2`, or `3` for paired layouts (seeds 0–2). The first VLM run downloads the model. Each run prints JSON decisions and motion outcomes; trial snapshots are overwritten as the scene advances.

## Files

- `system.py`: VLM prompt, inference, and command validation.
- `run_task.py`, `run_normal.py`, `run_hazard.py`: task loop and scenario entry points.
- `sim_bridge.py`, `rules.txt`: simulator interface and lab protocols.
- `images/`: saved MuJoCo snapshots, the compressed sorting video, and an animated preview.
- `manipulator_mujoco/Manipulator-Mujoco/`: bundled simulator source and robot assets; upstream license notices are retained.
- [Prototype report](docs/prototype_report.pdf): earlier, static-image prototype; it predates the current MuJoCo integration.
