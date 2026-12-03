import argparse
import json
import math
import os
import struct
import sys
import time
import zlib
from contextlib import ExitStack
from pathlib import Path

import gymnasium as gym
import manipulator_mujoco  # Registers AuboI5Env-v0 with Gymnasium.
import numpy as np


TUBE_COLORS = ("red", "blue", "yellow", "green")
RACK_SLOTS = tuple(
    f"{prefix}_{index}"
    for prefix in ("source_slot", "rack_slot")
    for index in range(1, 5)
)

TRAVEL_Z = 0.22
GRASP_Z_OFFSET = 0.0
PLACE_CLEARANCE = 0.001
APPROACH_SPEED = 0.25
POSITION_TOLERANCE = 0.003
ANGLE_TOLERANCE = 0.05
GRASP_POSITION_TOLERANCE = 0.015
RELEASE_HEIGHT_TOLERANCE = PLACE_CLEARANCE + 0.01
MOTION_TIMEOUT_S = 3.0
VIEWER_FPS = 30
# Turn the jaws across the row of tubes.
GRASP_QUAT_XYZW = [0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]


def quaternion_error(a, b):
    return 2 * math.acos(min(1.0, abs(float(np.dot(a, b)))))


def aligned_entity_id(xyz, entities, candidates):
    return next(
        (name for name in candidates
         if math.dist(xyz[:2], entities[name]["pose"]["xyz"][:2]) <= POSITION_TOLERANCE),
        None,
    )


def tube_in_hazard_bin(physics, body_name, bin_site):
    body_id = physics.model.name2id(body_name, "body")
    geom_id = physics.model.body_geomadr[body_id]
    radius, half_length = physics.model.geom_size[geom_id][:2]
    axis = physics.data.geom_xmat[geom_id].reshape(3, 3)[:, 2]
    # Project the cylinder onto each world axis to check its full extent.
    half_extent = half_length * np.abs(axis) + radius * np.sqrt(np.maximum(0, 1 - axis**2))
    offset = physics.data.geom_xpos[geom_id] - bin_site.xpos
    return bool(np.all(np.abs(offset) + half_extent <= bin_site.size + 0.002))


#gets current pose and camera data from simulator
def read_scene(env):
    scene = env.unwrapped
    physics = scene._physics
    ee_pose = scene._arm.get_eef_pose(physics)
    ee_xyz = ee_pose[:3].tolist()
    ee_quat = ee_pose[3:].tolist()
    gripper_angle = float(physics.bind(scene._gripper.joint).qpos[0])
    _, closed_angle = physics.bind(scene._gripper.actuator).ctrlrange
    if gripper_angle < 0.05:
        gripper = "open"
    elif gripper_angle > closed_angle - 0.05:
        gripper = "closed"
    else:
        gripper = "partially_closed"

    entities = {
        name: {"kind": "rack_slot", "pose": {"xyz": physics.named.data.site_xpos[name].tolist()}}
        for name in RACK_SLOTS
    }
    bin_site = None
    if scene._hazard_bin_site is not None:
        bin_site = physics.bind(scene._hazard_bin_site)
        entities["hazard_bin"] = {
            "kind": "hazard_bin",
            "pose": {"xyz": bin_site.xpos.tolist()},
            "rim_z": float(bin_site.xpos[2] + bin_site.size[2]),
        }
    held_tube_id = None
    for index, color in enumerate(TUBE_COLORS, start=1):
        body_name = f"tube_{color}"
        tube_id = f"source_{index}"
        w, x, y, z = physics.named.data.xquat[body_name]
        entities[tube_id] = {
            "kind": "tube",
            "sample_color": color,
            "pose": {
                "xyz": physics.named.data.xpos[body_name].tolist(),
                "quat_xyzw": [float(x), float(y), float(z), float(w)],
            },
        }
        if gripper != "open" and jaws_touch_tube(physics, body_name):
            held_tube_id = tube_id
        if bin_site is not None:
            entities[tube_id]["inside_hazard_bin"] = tube_in_hazard_bin(physics, body_name, bin_site)

    aligned_tube_id = aligned_rack_slot_id = None
    at_grasp_pose = at_release_pose = False
    if held_tube_id is not None:
        tube_xyz = entities[held_tube_id]["pose"]["xyz"]
        aligned_rack_slot_id = aligned_entity_id(
            tube_xyz, entities, (name for name in RACK_SLOTS if name.startswith("rack_slot_"))
        )
        if aligned_rack_slot_id is not None:
            slot_z = entities[aligned_rack_slot_id]["pose"]["xyz"][2]
            at_release_pose = abs(tube_xyz[2] - (slot_z + PLACE_CLEARANCE)) <= POSITION_TOLERANCE
    elif quaternion_error(ee_quat, GRASP_QUAT_XYZW) <= ANGLE_TOLERANCE:
        aligned_tube_id = aligned_entity_id(
            ee_xyz, entities, (name for name, entity in entities.items() if entity["kind"] == "tube")
        )
        if aligned_tube_id is not None:
            tube_z = entities[aligned_tube_id]["pose"]["xyz"][2]
            at_grasp_pose = abs(ee_xyz[2] - (tube_z + GRASP_Z_OFFSET)) <= POSITION_TOLERANCE

    return {
        "sim_time_s": float(physics.data.time),
        "source_layout": scene.source_layout,
        "current_state": {
            "end_effector_xyz": ee_xyz,
            "end_effector_quat_xyzw": ee_quat,
            "at_travel_height": ee_xyz[2] >= TRAVEL_Z - POSITION_TOLERANCE,
            "aligned_tube_id": aligned_tube_id,
            "aligned_rack_slot_id": aligned_rack_slot_id,
            "at_grasp_pose": at_grasp_pose,
            "at_release_pose": at_release_pose,
            "gripper": gripper,
            "gripper_angle_rad": gripper_angle,
            "held_tube_id": held_tube_id,
        },
        "entities": entities,
    }

#checks if gripper has touched a tube geom
def jaws_touch_tube(physics, tube_name):
    tube_body_id = physics.model.name2id(tube_name, "body")
    touching_bodies = set()
    for contact in physics.data.contact:
        geom_a, geom_b = contact.geom
        body_a, body_b = physics.model.geom_bodyid[[geom_a, geom_b]]
        if contact.efc_address < 0:
            continue
        if body_a == tube_body_id:
            touching_bodies.add(body_b)
        elif body_b == tube_body_id:
            touching_bodies.add(body_a)

    names = {physics.model.id2name(body, "body") for body in touching_bodies}
    return any(name and name.endswith("/left_finger") for name in names) and any(
        name and name.endswith("/right_finger") for name in names
    )

#defines start and end poses based on json model command + pose data from read_scene()
def decode_motion(command, current_state, entities):
    motion = command["motion"]
    x, y, z = current_state["end_effector_xyz"]
    quat = current_state["end_effector_quat_xyzw"]
    if motion == "up":
        return np.array([x, y, max(z, TRAVEL_Z), *quat]), None

    tube_id = command["target_object"]
    slot_id = command["target_destination"]
    tube_x, tube_y, tube_z = entities[tube_id]["pose"]["xyz"]
    destination = entities[slot_id]
    slot_x, slot_y, slot_z = destination["pose"]["xyz"]
    hazard_bin = destination["kind"] == "hazard_bin"
    held_tube_id = current_state["held_tube_id"]
    if held_tube_id is not None and held_tube_id != tube_id:
        raise ValueError(f"The gripper is holding {held_tube_id}. Finish that transfer first.")
    holding_tube = held_tube_id == tube_id
    grip = None

    if motion in ("move_to_tube", "move_to_rack", "move_to_hazard"):
        if not current_state["at_travel_height"]:
            raise ValueError("Move up to travel height before moving across the racks.")
        if motion == "move_to_tube":
            x, y = tube_x, tube_y
            quat = GRASP_QUAT_XYZW
        elif holding_tube:
            if (motion == "move_to_hazard") != hazard_bin:
                raise ValueError("Use move_to_hazard for the hazard bin and move_to_rack for a rack slot.")
            x, y = slot_x + (x - tube_x), slot_y + (y - tube_y)
        else:
            raise ValueError("Grasp the selected tube before moving to its destination.")
    elif motion == "down":
        if holding_tube:
            if hazard_bin:
                raise ValueError("Release the tube over the hazard bin from travel height.")
            target_xy = (slot_x + (x - tube_x), slot_y + (y - tube_y))
            target_z = slot_z + (z - tube_z) + PLACE_CLEARANCE
        else:
            target_xy = (tube_x, tube_y)
            target_z = tube_z + GRASP_Z_OFFSET
        if math.dist((x, y), target_xy) > 0.01:
            raise ValueError("Align with the tube or destination before descending.")
        z = min(z, target_z)
    elif motion == "grasp":
        if math.dist((x, y, z), (tube_x, tube_y, tube_z + GRASP_Z_OFFSET)) > GRASP_POSITION_TOLERANCE:
            raise ValueError("Move to the selected tube and descend before grasping.")
        grip = "close"
    elif motion == "release":
        if holding_tube and hazard_bin:
            if (not current_state["at_travel_height"]
                    or math.dist((tube_x, tube_y), (slot_x, slot_y)) > 0.02
                    or tube_z < destination["rim_z"] + 0.06):
                raise ValueError("Hold the tube above the center of the bin at travel height before releasing.")
        elif holding_tube and (
            math.dist((tube_x, tube_y), (slot_x, slot_y)) > 0.01
            or abs(tube_z - slot_z) > RELEASE_HEIGHT_TOLERANCE
        ):
            raise ValueError("Align the tube with its destination and descend before releasing.")
        grip = "open"
    else:
        raise ValueError(f"Unknown motion {motion!r}.")

    return np.array([x, y, z, *quat]), grip

#uses interface with mujoco from "manipulator-mujoco" repo. Computes torque and forces on joints and steps through sim. 
def motion_execute(env, command, viewer=None):
    scene = env.unwrapped
    physics = scene._physics
    state = read_scene(env)
    current_state = state["current_state"]
    target, grip = decode_motion(command, current_state, state["entities"])
    held_before = current_state["held_tube_id"]
    tube_id = held_before if command["motion"] == "up" else command["target_object"]
    dropping_into_bin = (
        grip == "open" and held_before is not None and command.get("target_destination") == "hazard_bin"
    )
    actuator = physics.bind(scene._gripper.actuator)
    joint = physics.bind(scene._gripper.joint)
    if grip:
        actuator.ctrl = actuator.ctrlrange[0 if grip == "open" else 1]
    if grip == "close":
        body_name = f"tube_{state['entities'][tube_id]['sample_color']}"

    dt = physics.model.opt.timestep
    start_xyz = np.array(current_state["end_effector_xyz"])
    displacement = target[:3] - start_xyz
    # A smooth start and stop helps keep a held tube from slipping in the jaws.
    travel_steps = max(1, math.ceil(1.5 * np.linalg.norm(displacement) / (APPROACH_SPEED * dt)))
    settle_seconds = 0.3 if grip == "open" else 0.12
    if dropping_into_bin:
        settle_seconds = 0.65
    settle_steps = math.ceil(settle_seconds / dt)
    stable_steps = 0
    status = "grasp_failed" if grip == "close" else "timed_out"
    waypoint = target.copy()
    # Allow longer moves to reach the goal before starting the settle check.
    max_steps = max(math.ceil(MOTION_TIMEOUT_S / dt), travel_steps + settle_steps + math.ceil(0.5 / dt))
    steps_per_frame = max(1, round(1.0 / (VIEWER_FPS * dt)))
    motion_start = time.monotonic()
    for step in range(1, max_steps + 1):
        fraction = min(step / travel_steps, 1.0)
        waypoint[:3] = start_xyz + (fraction**2 * (3.0 - 2.0 * fraction)) * displacement
        scene._controller.run(waypoint)
        physics.step()
        ee_pose = scene._arm.get_eef_pose(physics)
        position_error = math.dist(ee_pose[:3], target[:3])
        angle_error = quaternion_error(ee_pose[3:], target[3:])
        ready = (
            step >= travel_steps
            and position_error <= POSITION_TOLERANCE
            and angle_error <= ANGLE_TOLERANCE
        )
        if grip == "close":
            ready = ready and jaws_touch_tube(physics, body_name)
        elif grip == "open":
            ready = ready and float(joint.qpos[0]) < 0.05

        stable_steps = stable_steps + 1 if ready else 0
        settled = stable_steps >= settle_steps
        if viewer is not None and (settled or step == max_steps or step % steps_per_frame == 0):
            if viewer.is_running():
                delay = motion_start + step * dt - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                viewer.sync()
        if settled:
            status = "succeeded"
            break

    final = read_scene(env)
    final_state = final["current_state"]
    was_holding_tube = held_before is not None and held_before == tube_id
    if status == "succeeded" and dropping_into_bin:
        if not final["entities"][tube_id]["inside_hazard_bin"]:
            status = "placement_failed"
    elif status == "succeeded" and grip == "open" and was_holding_tube:
        tube_pose = final["entities"][tube_id]["pose"]
        tube_xyz = tube_pose["xyz"]
        qx, qy, _, _ = tube_pose["quat_xyzw"]
        upright = 1.0 - 2.0 * (qx**2 + qy**2) >= math.cos(math.radians(15))
        slot_xyz = final["entities"][command["target_destination"]]["pose"]["xyz"]
        if math.dist(tube_xyz, slot_xyz) > 0.01 or not upright:
            status = "placement_failed"
    elif status == "succeeded" and was_holding_tube:
        if final_state["held_tube_id"] != tube_id:
            status = "grasp_lost"

    return {
        "status": status,
        "goal_xyz": target[:3].tolist(),
        "position_error_m": round(position_error, 4),
        "gripper": final_state["gripper"],
        "gripper_angle_rad": round(final_state["gripper_angle_rad"], 4),
        "held_tube_id": final_state["held_tube_id"],
        "sim_time_s": final["sim_time_s"],
    }


#Save MuJoCo's 8-bit RGB frame using the Python standard library
def save_rgb_png(frame, path):
    def chunk(kind, data):
        contents = kind + data
        return struct.pack(">I", len(data)) + contents + struct.pack(">I", zlib.crc32(contents))

    height, width, _ = frame.shape
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = b"".join(b"\x00" + row.tobytes() for row in frame)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )


def capture_snapshot(env, image_path, renderer=None):
    image_path.parent.mkdir(parents=True, exist_ok=True)
    state = read_scene(env)
    if renderer is None:
        frame = env.render()
    else:
        scene = env.unwrapped
        renderer.update_scene(scene._physics.data.ptr, camera=scene._lab_camera_id)
        frame = renderer.render()
    save_rgb_png(frame, image_path)
    return {"image_path": str(image_path.resolve()), **state}

#python-python request handling, not Qwen based. 
def serve(env, image_path, viewer=None, renderer=None):
    for line in sys.stdin:
        request = json.loads(line)
        if request["operation"] == "snapshot":
            response = capture_snapshot(env, image_path, renderer)
        elif request["operation"] == "execute":
            try:
                response = motion_execute(env, request["command"], viewer)
            except ValueError as error:
                response = {"status": "rejected", "detail": str(error)}
        else:
            raise ValueError(f"Unknown operation {request['operation']!r}.")
        print(json.dumps(response), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--viewer", action="store_true", help="Show the live MuJoCo viewer.")
    parser.add_argument("--fallen-blue", action="store_true", help="Set up the fallen-blue-tube scenario.")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), help="Paired trial layout seed.")
    parser.add_argument(
        "--image-path", type=Path,
        default=Path(__file__).resolve().parent / "saves" / "snapshot.png",
    )
    args = parser.parse_args()
    if args.viewer and not args.serve:
        parser.error("--viewer requires --serve so the window stays open during the task.")

    if args.viewer:
        import mujoco
        from mujoco import viewer as mujoco_viewer

        if sys.platform == "darwin":
            os.environ["MUJOCO_GL"] = "disable"

    with ExitStack() as resources:
        env = gym.make(
            "manipulator_mujoco/AuboI5Env-v0", render_mode="rgb_array",
            fallen_blue=args.fallen_blue, layout_seed=args.seed,
        )
        resources.callback(env.close)
        env.reset(seed=args.seed)
        viewer = renderer = None
        if args.viewer:
            scene = env.unwrapped
            model = scene._physics.model.ptr
            data = scene._physics.data.ptr
            renderer = resources.enter_context(mujoco.Renderer(model, height=480, width=640))
            viewer = resources.enter_context(mujoco_viewer.launch_passive(
                model, data, show_left_ui=False, show_right_ui=False,
            ))
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = scene._lab_camera_id
            viewer.sync()

        if args.serve:
            serve(env, args.image_path, viewer, renderer)
        else:
            print(json.dumps(capture_snapshot(env, args.image_path), indent=2))


if __name__ == "__main__":
    main()
