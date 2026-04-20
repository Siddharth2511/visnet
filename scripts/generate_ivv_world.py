#!/usr/bin/env python3
"""Generate a Gazebo world SDF for the IVV camera layout configurations."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np


def look_at_rotation(camera_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    z_axis = target_pos - camera_pos
    z_axis = z_axis / np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    x_axis = np.cross(world_up, z_axis)
    if np.linalg.norm(x_axis) < 1e-6:
        world_up = np.array([0.0, 1.0, 0.0], dtype=float)
        x_axis = np.cross(world_up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def rpy_from_matrix(rotation: np.ndarray) -> tuple[float, float, float]:
    sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        pitch = math.atan2(-rotation[2, 0], sy)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = math.atan2(-rotation[1, 2], rotation[1, 1])
        pitch = math.atan2(-rotation[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


def make_camera_block(
    index: int,
    camera_pos: np.ndarray,
    look_at: np.ndarray,
    image_width: int,
    image_height: int,
    horizontal_fov: float,
) -> str:
    rotation = look_at_rotation(camera_pos, look_at)
    roll, pitch, yaw = rpy_from_matrix(rotation)
    x, y, z = camera_pos.tolist()
    return f"""
    <model name="camera_{index}">
      <pose>{x:.6f} {y:.6f} {z:.6f} {roll:.6f} {pitch:.6f} {yaw:.6f}</pose>
      <static>1</static>
      <link name="link">
        <pose>0 0 0 0 0 0</pose>
        <inertial>
          <mass>0.1</mass>
          <inertia>
            <ixx>0.000166667</ixx>
            <iyy>0.000166667</iyy>
            <izz>0.000166667</izz>
          </inertia>
        </inertial>
        <visual name="visual">
          <geometry>
            <box>
              <size>0.2 0.1 0.1</size>
            </box>
          </geometry>
          <material>
            <ambient>0.5 0 0 1</ambient>
            <diffuse>1 0 0 1</diffuse>
            <emissive>1 1 1 1</emissive>
          </material>
        </visual>
        <sensor name="camera_{index}" type="camera">
          <camera>
            <horizontal_fov>{horizontal_fov:.6f}</horizontal_fov>
            <image>
              <width>{image_width}</width>
              <height>{image_height}</height>
            </image>
            <clip>
              <near>0.1</near>
              <far>200</far>
            </clip>
            <camera_info_topic>camera_{index}/info</camera_info_topic>
          </camera>
          <always_on>1</always_on>
          <update_rate>30</update_rate>
          <visualize>false</visualize>
          <topic>camera_{index}/image</topic>
        </sensor>
      </link>
    </model>"""


def render_world(args: argparse.Namespace) -> str:
    look_at = np.array([args.look_at_x, args.look_at_y, args.look_at_z], dtype=float)
    layout = [
        np.array([args.layout_radius, args.layout_radius, args.camera_height], dtype=float),
        np.array([-args.layout_radius, args.layout_radius, args.camera_height], dtype=float),
        np.array([-args.layout_radius, -args.layout_radius, args.camera_height], dtype=float),
        np.array([args.layout_radius, -args.layout_radius, args.camera_height], dtype=float),
    ]
    cameras = "\n".join(
        make_camera_block(
            idx,
            pos,
            look_at,
            args.image_width,
            args.image_height,
            args.horizontal_fov,
        )
        for idx, pos in enumerate(layout)
    )
    return f"""<sdf version="1.8">
  <world name="purdue">
    <gravity>0 0 0</gravity>
    <physics name="1ms" type="ode">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"></plugin>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre</render_engine>
    </plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"></plugin>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"></plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"></plugin>
    <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"></plugin>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"></plugin>

    <scene>
      <ambient>1.0 1.0 1.0</ambient>
      <background>0.8 0.8 0.8</background>
      <grid>true</grid>
    </scene>

    <light name="sun" type="directional">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <attenuation>
        <range>1000</range>
        <constant>0.9</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <include>
      <uri>model://purdue</uri>
      <name>purdue</name>
      <pose>120 -338 0 0 0 0</pose>
    </include>
{cameras}
  </world>
</sdf>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Destination SDF path.")
    parser.add_argument("--layout-radius", type=float, required=True)
    parser.add_argument("--camera-height", type=float, default=2.0)
    parser.add_argument("--look-at-x", type=float, default=0.0)
    parser.add_argument("--look-at-y", type=float, default=0.0)
    parser.add_argument("--look-at-z", type=float, required=True)
    parser.add_argument("--image-width", type=int, default=1920)
    parser.add_argument("--image-height", type=int, default=1080)
    parser.add_argument("--horizontal-fov", type=float, default=1.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_world(args), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
