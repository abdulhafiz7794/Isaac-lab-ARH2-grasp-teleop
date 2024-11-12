# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Modifications Copyright (c) 2024 Abdul Hafiz Abdul Rahaman
# Modifications licensed under Apache-2.0
# SPDX-License-Identifier: Apache-2.0


# description:
# - Multi‑env InteractiveScene with ARH2 (USD from assets/, path resolved relative to this script)
# - Adds ground and dome light; spawns a rigid cone and a deformable cube
# - Periodic resets; random ARH2 joint position targets; deformable kinematic target updates
# - Starts a ZeroMQ REP server while SimulationContext steps and the scene writes/updates each frame
# - InteractiveScene: define assets via InteractiveSceneCfg fields (prim path + spawn cfg),
#   instantiate once to build, access via scene["name"], and centralize per‑step IO with
#   scene.write_data_to_sim() and scene.update(dt)
# - To request data via ZMQ, run `scripts/zmq_client-req_test.py` (sends "get_cube_pos" and prints replies)


"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# create argparser
parser = argparse.ArgumentParser(description="Tutorial on running IsaacSim via the AppLauncher.")
parser.add_argument("--size", type=float, default=0.06, help="Side-length of cuboid")
parser.add_argument(
    "--width", type=int, default=1280, help="Width of the viewport and generated images. Defaults to 1280"
)
parser.add_argument(
    "--height", type=int, default=720, help="Height of the viewport and generated images. Defaults to 720"
)
parser.add_argument("--num_envs", type=int, default=3, help="Number of environments to spawn.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""
import zmq
import json

from pathlib import Path

import torch

import isaacsim.core.utils.prims as prim_utils

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext

import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.assets import DeformableObject, DeformableObjectCfg

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim.spawners.from_files import UsdFileCfg
import isaaclab.sim.spawners.from_files as isaac_spawn

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass

from types import SimpleNamespace

# print(dir(isaac_spawn))

# Pre-defined configs
from isaaclab_assets import CARTPOLE_CFG  # isort:skip

from typing import List


# resolve script directory for asset paths
script_dir = Path(__file__).resolve().parent

import omni.usd
from pxr import Gf


@configclass
class ARH2SceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # ground plane
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8))
    )

    # articulation
    ARH2: ArticulationCfg = ArticulationCfg(
        prim_path = "{ENV_REGEX_NS}/ARH2",  # Regex to match all OriginX/Robot paths
        spawn=sim_utils.UsdFileCfg(
            usd_path=(script_dir.parent / "assets" / "ARH2_simplified.usd").as_posix(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=100.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.05) , joint_pos={'Index_J1': 0.0, 'Middle_J1': 0.0, 'Ring_J0': 0.0, 'Pinky_J0': 0.0, 'Thumb_J0': 0.3490658402442932, 
                                                'Index_J2': 0.0, 'Middle_J2': 0.0, 'Ring_J1': 0.0, 'Pinky_J1': 0.0, 'Thumb_J1': -0.8726646304130554, 
                                                'Index_J3': 0.0, 'Middle_J3': 0.0, 'Ring_J2': 0.0, 'Pinky_J2': 0.0, 'Thumb_J2': 0.0, 'Ring_J3': 0.0, 
                                                'Pinky_J3': 0.0, 'Thumb_J3': -0.6981316804885864}
        ),
        actuators={
            "all_joints": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                effort_limit=400.0,
                velocity_limit=10.0,
                stiffness=100.0,
                damping=10.0,
            ),
        },
    )
   

    # Rigid object (Cone)
    rgd_cone: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/rgd_cone", 
        spawn=sim_utils.ConeCfg(
            radius=0.06,
            height=0.1,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), metallic=0.2),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=[0.0, 0.0, 0.0]  # Offset cones wrt their respective origins
        ),
    )
    


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene, origins: torch.Tensor):
    """Runs the simulation loop."""
    # # -------- ZeroMQ Publisher Setup --------
    # context = zmq.Context()
    # socket = context.socket(zmq.PUB)
    # socket.bind("tcp://*:5555")  #  # Binds to port 5555, change the port if needed
    # print("[ZMQ] Publisher started on tcp://*:5555")

    # -------- ZeroMQ REPLY Server Setup --------
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind("tcp://*:5555")  # Wait for requests
    print("[ZMQ] REP server started on tcp://*:5555")

    # Extract scene entities
    robot = scene["ARH2"]
    cone_object = scene["rgd_cone"]
    print("cone_object = ", cone_object)
    cube_object = scene["def_cube"]
    print("cube_object = ", cube_object)
    # Define simulation stepping
    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    count = 0

    # Nodal kinematic targets of the deformable bodies
    nodal_kinematic_target = cube_object.data.nodal_kinematic_target.clone()
    
    # Simulate physics
    while simulation_app.is_running():
        # reset
        if count % 500 == 0:
            # reset counters
            sim_time = 0.0
            count = 0
            #-------------reset root state of cone--------------------
            root_state = cone_object.data.default_root_state.clone()
            # sample a random position on a cylinder around the origins
            root_state[:, :3] += origins
            root_state[:, :3] += math_utils.sample_cylinder(
                radius=0.1, h_range=(0.25, 0.5), size=cone_object.num_instances, device=cone_object.device
            )
            # write root state to simulation
            cone_object.write_root_pose_to_sim(root_state[:, :7])
            cone_object.write_root_velocity_to_sim(root_state[:, 7:])

            print("Cone instances:", cone_object.num_instances)
            print("Origins shape:", origins.shape)

            #------------reset the nodal state of the deformable cube----------------
            nodal_state = cube_object.data.default_nodal_state_w.clone()
            # apply random pose to the object
            pos_w = torch.rand(cube_object.num_instances, 3, device=sim.device) * 0.1 + origins
            quat_w = math_utils.random_orientation(cube_object.num_instances, device=sim.device)

            print("Cube instances:", cube_object.num_instances)
            print("Origins shape:", origins.shape)
            print("Nodal state shape:", nodal_state.shape)
            # print(scene["def_cube"].cfg.spawn.copy_from_source)
            nodal_state[..., :3] = cube_object.transform_nodal_pos(nodal_state[..., :3], pos_w, quat_w)
            # write nodal state to simulation
            cube_object.write_nodal_state_to_sim(nodal_state)
            # Write the nodal state to the kinematic target and free all vertices
            nodal_kinematic_target[..., :3] = nodal_state[..., :3]
            nodal_kinematic_target[..., 3] = 1.0
            cube_object.write_nodal_kinematic_target_to_sim(nodal_kinematic_target)

            #-------------reset root state of articulation robot--------------------
            # we offset the root state by the origin since the states are written in simulation world frame
            # if this is not done, then the robots will be spawned at the (0, 0, 0) of the simulation world
            root_state = robot.data.default_root_state.clone()
            root_state[:, :3] += origins
            robot.write_root_pose_to_sim(root_state[:, :7])
            robot.write_root_velocity_to_sim(root_state[:, 7:])
            # set joint positions with some noise
            joint_pos, joint_vel = robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone() ## clone the 
            joint_pos += torch.rand_like(joint_pos) * 0.1
            robot.write_joint_state_to_sim(joint_pos, joint_vel)

            # reset or clear internal buffers
            scene.reset()
            print("----------------------------------------")
            print("[INFO]: Resetting object and robot state...")
        
        # update the kinematic target for cubes at index 0 and 3
        # set vertex at index 0 to be kinematically constrained (0: constrained, 1: free)
        # def: nodal_kinematic_target(num_instances(list), vertex_indices, pos_and_constr), pos_and_constr --> [x,y,z,constr_flag]
        nodal_kinematic_target[[0], 0, 3] = 0.0
        # we slightly move the cube in the z-direction by picking the vertex at index 0
        nodal_kinematic_target[[0], 0, 2] += 0.001
        # write kinematic target to simulation
        cube_object.write_nodal_kinematic_target_to_sim(nodal_kinematic_target)
        
        if count % 100 == 0:
            # Apply random action
            # -- generate random joint efforts
            #efforts = torch.randn_like(robot.data.joint_pos) * 5.0
            joint_limits_lower = robot.data.joint_limits[..., 0].clone() # Lower limits
            joint_limits_upper = robot.data.joint_limits[..., 1].clone()  # Upper limits
            target_pos = joint_limits_lower + torch.rand_like(joint_limits_lower) * (joint_limits_upper - joint_limits_lower)
            # -- apply action to the robot
            #robot.set_joint_effort_target(efforts)
            robot.set_joint_position_target(target_pos)
        
        
        # write internal data to simulation
        scene.write_data_to_sim()

        # perform step
        sim.step()
        # update counter and sim-time
        sim_time += sim_dt
        count += 1
        # update buffers
        scene.update(sim_dt)

        # print the root position
        if count % 50 == 0:
            print(f"Cone_Root position (in world): {cone_object.data.root_state_w[:, :3]}")
            print(f"Cube_Root position (in world): {cube_object.data.root_pos_w[:, :3]}")
            # print(f"ARH_Root position (in world): {robot.data.default_root_state}")
            print(f"num_joints: {robot.num_joints}, num_bodies: {robot.num_bodies}, body_names: {robot.body_names}")
            print(f"is_initialized: {robot.is_initialized}, joint_names: {robot.joint_names}")
            print(f"actuators: {robot.actuators}")
            joint_limits_dict = {j: joint_limits_lower[0, i].item() for i, j in enumerate(robot.joint_names)}
            print(joint_limits_dict)
            print(f"upper limits: {joint_limits_upper}")

            # # zeromq publish
            # # Extract the position tensor and convert to list
            # cube_pos = cube_object.data.root_pos_w[0, :3].tolist()
            # # Convert to JSON string
            # cube_pos_msg = json.dumps({"cube_root_pos": cube_pos})
            # # Send via ZMQ
            # socket.send_string(cube_pos_msg)
            # print(f"[ZMQ] Published: {cube_pos_msg}")

            # zeromq reply
            # Non-blocking check for incoming request
            try:
                if socket.poll(1):  # 1ms timeout
                    message = socket.recv_string()
                    if message == "get_cube_pos":
                        cube_pos = cube_object.data.root_pos_w[0, :3].tolist()  # Extract the position tensor and convert to list
                        cube_pos_msg = json.dumps({"cube_root_pos": cube_pos}) # Convert to JSON string
                        socket.send_string(cube_pos_msg)  # Send via ZMQ
                        print(f"[ZMQ] Replied with: {cube_pos_msg}")
                    else:
                        socket.send_string("Unknown command")
            except zmq.ZMQError as e:
                print("[ZMQ] Error:", e)



def main():
    """Main function."""

    # Initialize the simulation context
    sim_cfg = sim_utils.SimulationCfg(dt=0.01, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view(eye=[2.5, 2.5, 2.5], target=[0.0, 0.0, 0.0])
   
    # Design scene by adding assets to it    
    scene_cfg = ARH2SceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)

    # for i, origin in enumerate(scene.env_origins):
    #     print(i, origin)
    #     def_path = f"/World/envs/env_{i}/def_cube"
    #     # prim_utils.create_prim(def_path, "Xform", translation=origin)
    #     if not prim_utils.is_prim_path_valid(def_path):
    #         prim_utils.create_prim(def_path, "Xform", translation=origin)
    #     else:
    #         print(f"[SKIP] Prim already exists at {def_path}")

    origins = [[0.5, 0.5, 0.1], [-0.5, 0.5, 0.1], [1, 1, 0.1]]
    # Create origins prims
    for i, origin in enumerate(scene.env_origins):
        prim_utils.create_prim(f"/World/Origin{i}", "Xform", translation=origin)
        
    # Deformable Object
    def_cfg = DeformableObjectCfg(
        prim_path= "/World/Origin.*/Cube",
        spawn=sim_utils.MeshCuboidCfg(
            size=(0.06, 0.06, 0.06),
            deformable_props=sim_utils.DeformableBodyPropertiesCfg(rest_offset=0.0, contact_offset=0.001),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.1, 0.0)),
            physics_material=sim_utils.DeformableBodyMaterialCfg(poissons_ratio=0.4, youngs_modulus=1e5),
        ),
        init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
        #debug_vis=True,
    )
    cube_object = DeformableObject(cfg=def_cfg)

    scene._deformable_objects["def_cube"] = cube_object

    # Play the simulator
    sim.reset() 
    # sim.SimulationContext.reset() is different from sim.SimulationContext.play() method 
    # as the latter only plays the timeline and does not initializes the physics handles.

    # Now we are ready!
    print("[INFO]: Setup complete...")

    print(scene["def_cube"].num_instances)

    # Run the simulator
    scene_origins =  scene.env_origins 
    run_simulator(sim, scene, scene_origins)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()