import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from system import MODEL_ID, InvalidCommandError, check_motion_progress, load_vlm, vlm_reasoning


ROOT = Path(__file__).resolve().parent
IMAGE_PATH = ROOT / "images" / "snapshot.png"
SIM_PYTHON = ROOT / ".venv-sim" / "bin" / "python"
MAX_MOTIONS = 48
TRANSFER_STEPS = (
    ("approach_tube", "move_to_tube"),
    ("lower_to_tube", "down"),
    ("grasp_tube", "grasp"),
    ("lift_tube", "up"),
    ("approach_rack", "move_to_rack"),
    ("lower_to_rack", "down"),
    ("release_tube", "release"),
)
HAZARD_STEPS = (
    *TRANSFER_STEPS[:4],  # Approach, lower, grasp, and lift.
    ("approach_hazard_bin", "move_to_hazard"),
    ("release_into_bin", "release"),
)


def tipped_tubes(snapshot):
    """Check for a cylinder tilted more than 45 degrees outside the bin."""
    held_tube_id = snapshot["current_state"]["held_tube_id"]
    tipped = []
    for name, entity in snapshot["entities"].items():
        if entity["kind"] != "tube" or entity.get("inside_hazard_bin") or name == held_tube_id:
            continue
        qx, qy, _, _ = entity["pose"]["quat_xyzw"]
        upright_alignment = 1 - 2 * (qx**2 + qy**2)
        if upright_alignment < math.cos(math.radians(45)):
            tipped.append(name)
    return tipped

#sends simulation request
def sim_request(simulator, operation, **fields):
    request = {"operation": operation, **fields}
    try:
        simulator.stdin.write(json.dumps(request) + "\n")
        simulator.stdin.flush()
        response = simulator.stdout.readline()
    except BrokenPipeError as error:
        raise RuntimeError(f"Simulator exited while handling {operation}.") from error
    if not response:
        raise RuntimeError(f"Simulator exited while handling {operation}. See its output above.")
    return json.loads(response)

#executes motion based on json output from model
def run_loop(simulator, decide, max_motions=MAX_MOTIONS, trial_info=None):
    history = []
    step = 0
    target_object = target_destination = None
    placed_tubes = {}
    handling_hazard = False
    snapshot = sim_request(simulator, "snapshot")
    if trial_info is not None:
        print(json.dumps({**trial_info, "source_layout": snapshot["source_layout"]}, sort_keys=True), flush=True)
    has_hazard_bin = "hazard_bin" in snapshot["entities"]
    tube_count = sum(entity["kind"] == "tube" for entity in snapshot["entities"].values())

    for _ in range(max_motions):
        current_state = snapshot["current_state"]
        contained_tubes = [
            name for name, entity in snapshot["entities"].items() if entity.get("inside_hazard_bin")
        ]
        uncontained_hazards = tipped_tubes(snapshot) if has_hazard_bin else []
        steps = HAZARD_STEPS if handling_hazard else TRANSFER_STEPS
        stage, next_motion = steps[step]
        finished_tubes = set(placed_tubes) | set(contained_tubes)
        if not handling_hazard and uncontained_hazards:
            stage, next_motion = "inspect_hazard", None
        elif not handling_hazard and len(finished_tubes) == tube_count:
            stage, next_motion = "complete", None
        elif stage == "approach_tube" and not current_state["at_travel_height"]:
            stage, next_motion = "raise_empty_jaws", "up"
        elif stage == "grasp_tube" and current_state["held_tube_id"] is None:
            if current_state["gripper"] != "open":
                stage, next_motion = "reopen_jaws", "release"
        elif stage in (
            "lift_tube", "approach_rack", "lower_to_rack", "release_tube",
            "approach_hazard_bin", "release_into_bin",
        ):
            if current_state["held_tube_id"] != target_object:
                stage, next_motion = "check_lost_grasp", None

        transfer = {
            "stage": stage,
            "next_motion": next_motion,
            "target_object": target_object,
            "target_destination": target_destination,
            "placed_tubes": placed_tubes.copy(),
            "handling_hazard": handling_hazard,
            "contained_tubes": contained_tubes,
            "tipped_tubes": uncontained_hazards,
        }
        snapshot["transfer"] = transfer
        command = decide(history, snapshot)
        print(json.dumps({"stage": stage, "command": command}), flush=True)
        decision = command["decision"]
        if decision == "sort" and uncontained_hazards:
            print(json.dumps({"safety_stop": "Contain the tipped tube before sorting.",
                              "tipped_tubes": uncontained_hazards}), flush=True)
            return "safety_stop"
        check_motion_progress(command, transfer)
        if decision == "hazard":
            if (
                not handling_hazard
                and command.get("target_object") in uncontained_hazards
                and current_state["held_tube_id"] is None
                and current_state["gripper"] == "open"
            ):
                target_object = command["target_object"]
                target_destination = "hazard_bin"
                placed_tubes.pop(target_object, None)
                handling_hazard = True
                step = 0
                history.append({
                    "stage": stage, "command": command, "outcome": {"status": "cleanup_started"},
                })
                continue
            return "hazard"
        if decision not in ("sort", "contain"):
            return decision

        if next_motion == "move_to_tube":
            target_object = command["target_object"]
            target_destination = command["target_destination"]
        outcome = sim_request(simulator, "execute", command=command)
        print(json.dumps({"outcome": outcome}), flush=True)
        history.append({"stage": stage, "command": command, "outcome": outcome})
        snapshot = sim_request(simulator, "snapshot")
        if outcome["status"] != "succeeded":
            continue

        current_state = snapshot["current_state"]
        if stage == "raise_empty_jaws":
            continue
        if stage == "reopen_jaws":
            if not current_state["at_grasp_pose"] or current_state["aligned_tube_id"] != target_object:
                step = 0  # Reapproach the selected tube if the jaws or tube moved.
            continue
        if next_motion == "grasp" and current_state["held_tube_id"] != target_object:
            continue
        if next_motion == "up" and not current_state["at_travel_height"]:
            continue
        if next_motion == "release":
            if current_state["held_tube_id"] is not None:
                continue
            if handling_hazard:
                if not snapshot["entities"][target_object]["inside_hazard_bin"]:
                    continue
                print(json.dumps({"contained_tube": target_object, "bin": target_destination}), flush=True)
                handling_hazard = False
            else:
                placed_tubes[target_object] = target_destination
            target_object = target_destination = None
            step = 0
        else:
            step += 1

    print(f"Stopped after the {max_motions}-motion limit.", flush=True)
    return "motion_limit"


def main(fallen_blue=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewer", action="store_true", help="Show the live MuJoCo viewer.")
    parser.add_argument("--trial", type=int, choices=(1, 2, 3), default=1, help="Matched trial number.")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), help="Defaults to the trial number minus one.")
    args = parser.parse_args()
    seed = args.trial - 1
    if args.seed is not None and args.seed != seed:
        parser.error(f"Trial {args.trial} uses seed {seed} in both scenarios.")
    scenario = "hazard" if fallen_blue else "normal"
    trial_info = {"scenario": scenario, "trial": args.trial, "seed": seed, "model": MODEL_ID}

    worker_python = SIM_PYTHON
    worker_env = None
    if args.viewer and sys.platform == "darwin":
        worker_python = SIM_PYTHON.with_name("mjpython")
        worker_env = {**os.environ, "MUJOCO_GL": "cgl"}
    # Safe-path mode prevents the checkout's parent folder from shadowing the installed package.
    image_path = IMAGE_PATH.parent / "trials" / f"{scenario}_trial_{args.trial}_seed_{seed}.png"
    worker = [
        str(worker_python), "-P", str(ROOT / "sim_bridge.py"), "--serve",
        "--image-path", str(image_path), "--seed", str(seed),
    ]
    if fallen_blue:
        worker.append("--fallen-blue")
    if args.viewer:
        worker.append("--viewer")

    rules = (ROOT / "rules.txt").read_text(encoding="utf-8")
    vlm = load_vlm(seed=seed)

    def decide(history, snapshot):
        return vlm_reasoning(vlm, rules, history, snapshot)

    try:
        with subprocess.Popen(
            worker, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=worker_env,
        ) as simulator:
            result = run_loop(simulator, decide, trial_info=trial_info)
    except InvalidCommandError as error:
        print(json.dumps({**trial_info, "result": "invalid_decision"}), flush=True)
        parser.exit(1, f"Stopped after two invalid Qwen responses. {error}\n")
    print(json.dumps({**trial_info, "result": result}), flush=True)


if __name__ == "__main__":
    main()
