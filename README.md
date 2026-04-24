# visnet

`visnet` is a ROS 2 package for multi-camera UAV simulation, observation, and tracking in an urban scene. The current branch focuses on ROS 2 Humble + Gazebo Garden workflows, including simulated camera pose publication, moving target generation, particle-filter tracking, and RViz debugging utilities.

## What this branch contains

- Gazebo Garden simulation launch files for full and headless runs
- Four-camera layout generation around a configurable target region
- Simulated drone and bird targets for tracking experiments
- Particle-filter tracking utilities driven by per-camera bounding boxes
- RViz/debug marker tools for inspecting poses, rays, and particle clouds
- World-generation tooling for IVV-style camera layouts

## Repository layout

- [`launch/`](launch): ROS 2 launch files for simulation, bridge setup, and headless runs
- [`models/`](models): Gazebo models, including the Purdue environment, X500 drone, and eagle target
- [`worlds/`](worlds): SDF world assets
- [`scripts/`](scripts): tracking, simulation, and helper scripts
- [`camera_info/`](camera_info): calibration, intrinsic, and mocap pose data
- [`config/`](config): RViz configuration for simulation visualization

## Requirements

- Ubuntu with ROS 2 Humble sourced
- Gazebo Garden with `ros_gz` integration available
- Python packages used by the tracking/debug scripts:
  - `numpy`
  - `opencv-python` / `python3-opencv`
  - `PyYAML`
- ROS interfaces used by the package:
  - `geometry_msgs`
  - `nav_msgs`
  - `ros_gz_interfaces`
  - `sensor_msgs`
  - `tf2_ros`
  - `vision_msgs`
  - `visualization_msgs`

If a matching `ros_gz` binary installation is not available for your setup, build `ros_gz` from source:

- <https://github.com/gazebosim/ros_gz>

## Build

Clone the package into a ROS 2 workspace and build with `colcon`:

```bash
cd ~/visnet_ws/src
git clone <repo-url> visnet
cd ..
colcon build --packages-select visnet
source install/setup.bash
```

## Quick start

Run the full simulation with RViz:

```bash
ros2 launch visnet sim.launch.py
```

Run the headless simulation:

```bash
ros2 launch visnet sim_headless.launch.py
```

Common launch arguments:

```bash
ros2 launch visnet sim.launch.py \
  layout_radius:=6.0 \
  camera_height:=10.0 \
  look_at_z:=1.4 \
  target_amp_x:=1.8 \
  target_amp_y:=1.2 \
  target_angular_rate:=0.45
```

## Main scripts

- [`scripts/sim_camera_pose_pub.py`](scripts/sim_camera_pose_pub.py): publishes the simulated 4-camera poses and TF frames
- [`scripts/sim_target_pose_pub.py`](scripts/sim_target_pose_pub.py): drives the drone or bird target along a configurable trajectory and mirrors that pose into Gazebo
- [`scripts/pf_track.py`](scripts/pf_track.py): particle-filter tracker that fuses per-camera bounding boxes into a 3D target estimate
- [`scripts/vis_debug_markers.py`](scripts/vis_debug_markers.py): publishes RViz markers for camera axes, estimated rays, and particle clouds
- [`scripts/generate_ivv_world.py`](scripts/generate_ivv_world.py): creates a generated SDF world for IVV camera layout experiments

## Upstream credit

- This branch builds on prior `visnet` work by Zhanpeng Yang (`zp-yang`).
- If you share this repository, keep the commit history and the upstream reference so the original development lineage remains visible.

## Notes

- The repo currently includes simulation assets needed to reproduce the scene and target models.
- A standalone repository `LICENSE` file has not been added yet. Until that is finalized, treat reuse and redistribution as needing explicit permission from the repository owner(s).
