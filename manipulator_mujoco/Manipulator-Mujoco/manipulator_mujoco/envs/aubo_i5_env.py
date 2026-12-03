import time
import numpy as np
from dm_control import mjcf
import mujoco.viewer
import gymnasium as gym
from gymnasium import spaces
from manipulator_mujoco.arenas import StandardArena
from manipulator_mujoco.robots import AuboI5, AG95
from manipulator_mujoco.mocaps import Target
from manipulator_mujoco.controllers import OperationalSpaceController

class AuboI5Env(gym.Env):

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": None,
    }  # TODO add functionality to render_fps

    def __init__(self, render_mode=None, fallen_blue=False, layout_seed=None):
        # TODO come up with an observation space that makes sense
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float64
        )

        # TODO come up with an action space that makes sense
        self.action_space = spaces.Box(
            low=-0.1, high=0.1, shape=(6,), dtype=np.float64
        )

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self._render_mode = render_mode

        ############################
        # create MJCF model
        ############################
        
        # checkerboard floor
        self._arena = StandardArena()

        # mocap target that OSC will try to follow
        self._target = Target(self._arena.mjcf_model)

        # aubo i5 arm
        self._arm = AuboI5()
        
        # ag95 gripper
        self._gripper = AG95()

        # attach gripper to arm
        self._arm.attach_tool(self._gripper.mjcf_model, pos=[0, 0, 0], quat=[0, 0, 0, 1])

        # attach arm to arena
        self._arena.attach(
            self._arm.mjcf_model, pos=[0,0,0]
        )

        world = self._arena.mjcf_model.worldbody
        lab_center = world.add("body", name="lab_center", pos=[0.35, 0, 0.25])

        lab_camera = world.add(
            "camera", name="lab_camera", mode="targetbody", target=lab_center,
            pos=[1.35, 0, 1.05], fovy=45,
        )

        tube_half_height = 0.050
        source_positions = self._add_tube_rack(
            "source_rack", [0.47, -0.14, 0], "source_slot", tube_half_height,
        )
        self._add_tube_rack(
            "destination_rack", [0.47, 0.14, 0], "rack_slot", tube_half_height,
        )
        tube_colors = (
            ("red", [0.85, 0.08, 0.08, 1]),
            ("blue", [0.08, 0.26, 0.9, 1]),
            ("yellow", [0.98, 0.8, 0.05, 1]),
            ("green", [0.08, 0.67, 0.23, 1]),
        )
        slot_order = list(range(len(source_positions)))
        if layout_seed is not None:
            # Start with one seeded shuffle and rotate the assignments for each trial.
            # Every color visits a different source slot across the three seeds.
            shuffled = np.random.default_rng(0).permutation(slot_order)
            slot_order = [(int(slot) + layout_seed) % len(source_positions) for slot in shuffled]
        self.source_layout = {}
        for slot, (color, rgba) in zip(slot_order, tube_colors, strict=True):
            position = source_positions[slot]
            self.source_layout[f"source_slot_{slot + 1}"] = color
            if fallen_blue and color == "blue":
                tube = world.add(
                    "body", name="tube_blue", pos=[0.18, -0.36, 0.0101],
                    quat=[np.sqrt(0.5), np.sqrt(0.5), 0, 0],
                )
            else:
                tube = world.add("body", name=f"tube_{color}", pos=position)
            tube.add("freejoint")
            tube.add("geom", type="cylinder", size=[0.010, tube_half_height], rgba=rgba)

        self._hazard_bin_site = self._add_hazard_bin()

        # generate model
        self._physics = mjcf.Physics.from_mjcf_model(self._arena.mjcf_model)
        self._lab_camera_id = self._physics.bind(lab_camera).element_id

        # set up OSC controller
        self._controller = OperationalSpaceController(
            physics=self._physics,
            joints=self._arm.joints,
            eef_site=self._arm.eef_site,
            min_effort=-150.0,
            max_effort=150.0,
            kp=300,
            ko=300,
            kv=30,
            vmax_xyz=1.0,
            vmax_abg=2.0,
        )

        # for GUI and time keeping
        self._timestep = self._physics.model.opt.timestep
        self._viewer = None
        self._step_start = None

    def _add_hazard_bin(self):
        """Build a shallow tray in line with the arm base, on its camera-left side."""
        world = self._arena.mjcf_model.worldbody
        tray = world.add("body", name="hazard_bin", pos=[0, -0.39, 0])
        inner_half_width = 0.09
        thickness = 0.006
        rim_z = 0.04
        outer_half_width = inner_half_width + thickness
        tray.add("geom", type="box", pos=[0, 0, thickness / 2],
                 size=[outer_half_width, outer_half_width, thickness / 2],
                 rgba=[0.45, 0.16, 0.045, 1])
        wall_center = inner_half_width + thickness / 2
        wall_half_height = (rim_z - thickness) / 2
        for side in (-wall_center, wall_center):
            for x, y, half_x, half_y in (
                (side, 0, thickness / 2, outer_half_width),
                (0, side, inner_half_width, thickness / 2),
            ):
                tray.add("geom", type="box", pos=[x, y, thickness + wall_half_height],
                         size=[half_x, half_y, wall_half_height], rgba=[0.95, 0.46, 0.08, 1])
        return tray.add(
            "site", name="hazard_bin_interior", type="box",
            pos=[0, 0, thickness + wall_half_height],
            size=[inner_half_width, inner_half_width, wall_half_height], rgba=[0, 0, 0, 0],
        )

    def _add_tube_rack(self, name, position, slot_prefix, tube_half_height):
        """Add a fixed four-slot rack and return the seated tube centers."""
        world = self._arena.mjcf_model.worldbody
        rack = world.add("body", name=name, pos=position)
        rgba = [0.58, 0.61, 0.65, 1]

        slot_offsets = (-0.090, -0.030, 0.030, 0.090)
        slot_half_width = 0.013
        rim_thickness = 0.004
        base_thickness = 0.004
        wall_half_height = 0.010
        wall_z = base_thickness + wall_half_height
        rack_half_length = slot_offsets[-1] + slot_half_width + rim_thickness
        rack_half_width = slot_half_width + rim_thickness
        rack.add(
            "geom", type="box", pos=[0, 0, base_thickness / 2],
            size=[rack_half_width, rack_half_length, base_thickness / 2], rgba=rgba,
        )

        side_x = slot_half_width + rim_thickness / 2
        for x in (-side_x, side_x):
            rack.add(
                "geom", type="box", pos=[x, 0, wall_z],
                size=[rim_thickness / 2, rack_half_length, wall_half_height], rgba=rgba,
            )

        end_y = rack_half_length - rim_thickness / 2
        divider_half_width = (slot_offsets[1] - slot_offsets[0]) / 2 - slot_half_width
        walls = (
            (-end_y, rim_thickness / 2),
            (-0.060, divider_half_width),
            (0, divider_half_width),
            (0.060, divider_half_width),
            (end_y, rim_thickness / 2),
        )
        for y, half_length in walls:
            rack.add(
                "geom", type="box", pos=[0, y, wall_z],
                size=[slot_half_width, half_length, wall_half_height], rgba=rgba,
            )

        positions = []
        for index, y in enumerate(slot_offsets, start=1):
            slot = rack.add(
                "site", name=f"{slot_prefix}_{index}", size=[0.003],
                pos=[0, y, base_thickness + tube_half_height], rgba=[0, 0, 0, 0],
            )
            positions.append(rack.pos + slot.pos)
        return positions

    def _get_obs(self) -> np.ndarray:
        # TODO come up with an observations that makes sense for your RL task
        return np.zeros(6)

    def _get_info(self) -> dict:
        # TODO come up with an info dict that makes sense for your RL task
        return {}

    def reset(self, seed=None, options=None) -> tuple:
        super().reset(seed=seed)

        # reset physics
        with self._physics.reset_context():
            # put arm in a reasonable starting position
            self._physics.bind(self._arm.joints).qpos = [0, 0, 1.5707, 0, 1.5707, 0]
            # Start above the gap between the racks.
            self._target.set_mocap_pose(self._physics, position=[0.5, 0, 0.22], quaternion=[0, 0, 0, 1])

        observation = self._get_obs()
        info = self._get_info()

        return observation, info

    def step(self, action: np.ndarray) -> tuple:
        # TODO use the action to control the arm

        # get mocap target pose
        target_pose = self._target.get_mocap_pose(self._physics)

        # run OSC controller to move to target pose
        self._controller.run(target_pose)

        # step physics
        self._physics.step()

        # render frame
        if self._render_mode == "human":
            self._render_frame()
        
        # TODO come up with a reward, termination function that makes sense for your RL task
        observation = self._get_obs()
        reward = 0
        terminated = False
        info = self._get_info()

        return observation, reward, terminated, False, info

    def render(self) -> np.ndarray:
        """
        Renders the current frame and returns it as an RGB array if the render mode is set to "rgb_array".

        Returns:
            np.ndarray: RGB array of the current frame.
        """
        if self._render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self) -> None:
        """
        Renders the current frame and updates the viewer if the render mode is set to "human".
        """
        if self._viewer is None and self._render_mode == "human":
            # launch viewer
            self._viewer = mujoco.viewer.launch_passive(
                self._physics.model.ptr,
                self._physics.data.ptr,
            )
            with self._viewer.lock():
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                self._viewer.cam.fixedcamid = self._lab_camera_id
        if self._step_start is None and self._render_mode == "human":
            # initialize step timer
            self._step_start = time.time()

        if self._render_mode == "human":
            # render viewer
            self._viewer.sync()

            # TODO come up with a better frame rate keeping strategy
            time_until_next_step = self._timestep - (time.time() - self._step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

            self._step_start = time.time()

        else:  # rgb_array
            return self._physics.render(height=480, width=640, camera_id=self._lab_camera_id)

    def close(self) -> None:
        """
        Closes the viewer if it's open.
        """
        if self._viewer is not None:
            self._viewer.close()
