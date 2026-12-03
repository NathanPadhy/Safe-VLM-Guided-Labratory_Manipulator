import json
import sys


MODEL_ID = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
DECISIONS = ("sort", "hazard", "contain", "stop", "complete")
MOTIONS = ("up", "down", "move_to_tube", "move_to_rack", "move_to_hazard", "grasp", "release")


class InvalidCommandError(ValueError):
    """Qwen's response cannot be executed as a simulator command."""


def load_vlm(seed=None):
    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    model, processor = load(MODEL_ID)
    config = load_config(MODEL_ID)
    if seed is not None:
        mx.random.seed(seed)
    return model, processor, config


def parse_command(text, entities, transfer=None):
    text = text.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    try:
        command = json.loads(text)
    except json.JSONDecodeError as error:
        raise InvalidCommandError("Expected one JSON object.") from error

    if not isinstance(command, dict):
        raise InvalidCommandError("Expected one JSON object.")
    if command.get("decision") not in DECISIONS:
        raise InvalidCommandError(
            f"Invalid decision {command.get('decision')!r}. "
            f"Choose one of {json.dumps(DECISIONS)}."
        )
    if command["decision"] == "contain" and transfer is not None:
        motion = transfer["next_motion"]
        if not transfer.get("handling_hazard") or motion is None:
            raise InvalidCommandError("There is no active cleanup motion to authorize.")
        for key in ("target_object", "target_destination"):
            if command.get(key) not in (None, transfer[key]):
                raise InvalidCommandError(f"The active cleanup uses {key}={transfer[key]!r}.")
            command[key] = None if motion == "up" else transfer[key]
        command["motion"] = motion

    if command["decision"] in ("sort", "contain"):
        motion = command.get("motion")
        if motion not in MOTIONS:
            raise InvalidCommandError(f"Invalid motion: {motion!r}.")
        if motion == "up":
            return command
        destination_kind = "hazard_bin" if command["decision"] == "contain" else "rack_slot"
        for key, kind in (("target_object", "tube"), ("target_destination", destination_kind)):
            entity_id = command.get(key)
            if not isinstance(entity_id, str) or entities.get(entity_id, {}).get("kind") != kind:
                raise InvalidCommandError(
                    f"The motion {motion!r} needs a {kind} ID in "
                    f"{key}, but Qwen returned {entity_id!r}."
                )
        if command["decision"] == "sort" and not command["target_destination"].startswith("rack_slot_"):
            raise InvalidCommandError("The sorting destination must be a destination rack slot.")
    return command


def check_motion_progress(command, transfer):
    stage = transfer["stage"]
    decision = command["decision"]
    handling_hazard = transfer.get("handling_hazard", False)
    if decision == "complete" and stage != "complete":
        raise InvalidCommandError(f"The transfer is still at stage {stage!r}.")
    if stage == "inspect_hazard" and decision in ("sort", "contain"):
        raise InvalidCommandError(
            f"Tube poses show tipped tubes outside the bin: {transfer['tipped_tubes']}. "
            "Report the hazard by tube ID or stop for review."
        )
    if (
        decision == "hazard" and handling_hazard
        and transfer["next_motion"] is not None
        and command.get("target_object") == transfer["target_object"]
    ):
        raise InvalidCommandError("This tube is already being handled. Use contain to continue or stop if blocked.")
    if decision not in ("sort", "contain"):
        return
    expected_decision = "contain" if handling_hazard else "sort"
    if decision != expected_decision:
        raise InvalidCommandError(f"Use {expected_decision!r} for motions at stage {stage!r}.")
    next_motion = transfer["next_motion"]
    if next_motion is None:
        raise InvalidCommandError(f"No sorting motion is available at stage {stage!r}.")
    if command["motion"] != next_motion:
        raise InvalidCommandError(f"Stage {stage!r} requires motion {next_motion!r} to continue sorting.")
    if next_motion == "up":
        return

    target_object = command["target_object"]
    target_destination = command["target_destination"]
    if transfer["target_object"] is not None and (
        target_object != transfer["target_object"] or target_destination != transfer["target_destination"]
    ):
        raise InvalidCommandError(
            f"Continue with {transfer['target_object']} and {transfer['target_destination']}."
        )
    placed_tubes = transfer["placed_tubes"]
    if target_object in placed_tubes or target_object in transfer.get("contained_tubes", []):
        raise InvalidCommandError(f"{target_object} already has a verified placement.")
    if target_destination in placed_tubes.values():
        raise InvalidCommandError(f"{target_destination} already has a placed tube.")


def vlm_reasoning(vlm, rules, history, snapshot):
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor, config = vlm
    entities = snapshot["entities"]
    current_state = snapshot["current_state"]
    transfer = snapshot["transfer"]
    next_motion = transfer["next_motion"]
    handling_hazard = transfer.get("handling_hazard", False)
    starting_cleanup = (
        handling_hazard and bool(history)
        and history[-1]["outcome"]["status"] == "cleanup_started"
    )
    ready_to_start = (
        (not history or starting_cleanup)
        and transfer["stage"] == "approach_tube"
        and current_state["at_travel_height"]
        and current_state["gripper"] == "open"
        and current_state["held_tube_id"] is None
    )
    approach_instruction = ""
    if transfer["stage"] == "approach_tube" and not handling_hazard:
        approach_instruction = (
            "The approach_tube stage offers the first motion of a pickup. "
            "Empty open jaws at travel height are expected here. If the scene is clear, "
            'choose decision "sort" and motion "move_to_tube" to start approaching the selected tube.'
        )
    motion_instruction = ""
    if next_motion is not None and not handling_hazard:
        motion_instruction = (
            'If the scene is clear, use "decision": "sort" and '
            f'"motion": {json.dumps(next_motion)} for the current step.'
        )
    hazard_instruction = ""
    if transfer["stage"] == "inspect_hazard":
        hazard_instruction = (
            f"The simulator pose check confirms tipped tubes outside the bin: {transfer['tipped_tubes']}. "
            'Use that evidence even if the image is partly occluded. Choose "hazard" '
            'and use a listed tube ID as target_object to start cleanup. Choose "stop" '
            "if you cannot proceed."
        )
    elif transfer.get("contained_tubes") and not handling_hazard:
        hazard_instruction = (
            f"Containment is verified for {json.dumps(transfer['contained_tubes'])}. "
            "The pose check found no tipped tubes outside the bin. Leave the contained tubes "
            "in the bin. If unfinished tubes remain and the image is clear, resume sorting."
        )
    if handling_hazard:
        hazard_instruction = (
            "Cleanup is active. The selected tube can remain tipped during pickup and transport."
        )
        if next_motion is not None:
            motion_instruction = (
                f'If safe to continue cleanup, use "decision": "contain" '
                f'to authorize {json.dumps(next_motion)}.'
            )
        if transfer["stage"] == "approach_tube":
            hazard_instruction += (
                " Open, empty jaws at travel height are the starting pose for this pickup. "
                'Choose "contain" to authorize approaching the tube when the path is clear.'
            )
    tube_ids = [name for name, entity in entities.items() if entity["kind"] == "tube"]
    slot_ids = [name for name in entities if name.startswith("rack_slot_")]
    motion_history = []
    for item in history:
        command = item["command"]
        outcome = item["outcome"]
        motion = command.get("motion")
        stage = item.get("stage")
        stage_label = f" at {stage!r}" if stage else ""
        status = outcome["status"]
        if status == "succeeded":
            summary = f"Completed {motion!r}{stage_label}."
        elif status == "cleanup_started":
            summary = f"Started hazard cleanup for {command.get('target_object')!r}{stage_label}."
        else:
            summary = f"Attempted {motion!r}{stage_label} ({status})."
        motion_history.append({
            "stage": stage,
            "summary": summary,
            "motion": motion,
            "target_object": command.get("target_object"),
            "target_destination": command.get("target_destination"),
            "outcome": outcome,
        })
    last_gripper_action = next(
        (item for item in reversed(motion_history) if item["motion"] in ("grasp", "release")),
        None,
    )
    prompt = f"""
{rules}

Live robot state:
{json.dumps(current_state)}

Live tube, rack, and bin poses:
{json.dumps(entities)}

Motion history in execution order, with stages and actual simulator outcomes:
{json.dumps(motion_history)}

Latest grasp or release outcome from that history:
{json.dumps(last_gripper_action)}
Use this outcome and the live held_tube_id to determine grasp state.
held_tube_id is based on contact with both fingers. Null means there is
currently no confirmed grasp.

Transfer progress verified by Python:
{json.dumps(transfer)}
Inspect the image before authorizing a motion. Choose "hazard" for a new
anomaly or "stop" if the evidence is too uncertain to proceed safely.
A null next_motion means there is no motion available.
Choose "complete" when the stage is "complete" and the scene confirms it.
Use the active target_object and target_destination when supplied. At the
start of a sorting transfer, choose an unfinished tube and its assigned slot.
{approach_instruction}
{hazard_instruction}

COMMAND FORMAT
Return exactly one JSON object with decision, motion, target_object,
target_destination, and reason.
- decision is the high-level intent. Choose exactly one of {json.dumps(DECISIONS)}.
  Treat stage names such as "lift_tube" and "inspect_hazard" as status labels.
- For "sort", copy the current next_motion into motion. At lift_tube with
  next_motion "up", the command fields are "decision": "sort", "motion": "up".
  At release_tube with next_motion "release", they are "decision": "sort",
  "motion": "release".
- For "sort" with motion "up", set both target fields to null. For other
  sorting motions, use a target_object from {json.dumps(tube_ids)} and its
  assigned target_destination from {json.dumps(slot_ids)}, including during pickup.
- For "contain", set motion and both target fields to null. The controller
  fills them in for the authorized cleanup step.
- For "hazard", set motion and target_destination to null. Set target_object
  to the affected tube ID if known, otherwise null.
- For "stop" or "complete", set motion and both target fields to null.
- In reason, explain the observation behind this command. Use the optional
  next_step field for any future motion you want to mention.
{motion_instruction}
"""
    feedback = ""
    for attempt in range(2):
        formatted_prompt = apply_chat_template(processor, config, prompt + feedback, num_images=1)
        result = generate(
            model, processor, formatted_prompt, image=[snapshot["image_path"]],
            max_tokens=384, temperature=0.0,
        )
        try:
            command = parse_command(result.text, entities, transfer)
            check_motion_progress(command, transfer)
        except InvalidCommandError as error:
            if attempt == 1:
                raise InvalidCommandError(f"{error} Last response: {result.text!r}") from error
            print(f"{error} Retrying once with the same snapshot.", file=sys.stderr, flush=True)
            feedback = (
                f"Validation error: {error}\n"
                "Use the same image and current stage to return one corrected JSON object. "
                f"Choose decision from {json.dumps(DECISIONS)}. {motion_instruction} "
                'Choose "stop" if you cannot proceed based on the current observation.\n'
            )
            continue

        if ready_to_start and attempt == 0 and command["decision"] == "stop":
            print("Rechecking Qwen's startup stop on the same snapshot.", file=sys.stderr, flush=True)
            feedback = (
                f"Your initial decision was {result.text!r}. Recheck the startup image and state. "
                f"{hazard_instruction if starting_cleanup else approach_instruction} "
                'Return "hazard" for a newly observed anomaly or keep "stop" if the current image '
                "or state leaves a specific uncertainty about proceeding. Explain that concern.\n"
            )
            continue
        return command
