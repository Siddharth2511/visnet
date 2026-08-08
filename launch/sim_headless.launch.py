# Copyright 2019 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.actions import IncludeLaunchDescription
from launch.actions import SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')
    pkg_visnet = get_package_share_directory('visnet')
    model_path = os.path.join(pkg_visnet, 'models')
    current_resource_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    gz_resource_path = (
        f'{model_path}{os.pathsep}{current_resource_path}'
        if current_resource_path else model_path
    )

    set_gz_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=gz_resource_path
    )

    world_sdf = LaunchConfiguration('world_sdf')
    use_world_rig = LaunchConfiguration('use_world_rig')
    layout_radius = LaunchConfiguration('layout_radius')
    camera_height = LaunchConfiguration('camera_height')
    look_at_x = LaunchConfiguration('look_at_x')
    look_at_y = LaunchConfiguration('look_at_y')
    look_at_z = LaunchConfiguration('look_at_z')
    target_center_x = LaunchConfiguration('target_center_x')
    target_center_y = LaunchConfiguration('target_center_y')
    target_altitude = LaunchConfiguration('target_altitude')
    target_amp_x = LaunchConfiguration('target_amp_x')
    target_amp_y = LaunchConfiguration('target_amp_y')
    target_vertical_amp = LaunchConfiguration('target_vertical_amp')
    target_angular_rate = LaunchConfiguration('target_angular_rate')

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')),
        launch_arguments={
            'gz_args': ['-v 4 -s --headless-rendering -r ', world_sdf]
        }.items(),
    )

    # RViz
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(pkg_visnet, 'config', 'visnet_sim.rviz')],
        condition=IfCondition(LaunchConfiguration('rviz'))
    )

    # Image Bridge
    cameras = [f'camera_{i}/image' for i in range(4)]
    bridge = Node(
        package='ros_gz_image',
        executable='image_bridge',
        arguments=cameras,
        output='screen'
    )

    # CameraInfo Bridge
    camera_infos = [
        f'/camera_{i}/info@sensor_msgs/msg/CameraInfo@gz.msgs.CameraInfo'
        for i in range(4)
    ]
    camera_info_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=camera_infos,
        output='screen'
    )

    # Service Bridge
    service_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['/world/purdue/set_pose@ros_gz_interfaces/srv/SetEntityPose']
    )

    # Spawn drone target.
    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'drone1',
            '-x', '0',
            '-y', '0',
            '-z', '0.5',
            '-file', 'x500'
        ],
        output='screen'
    )

    # Spawn second object for MOT experiments as a bird model.
    spawn_bird = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'bird1',
            '-x', '3.0',
            '-y', '0.0',
            '-z', '0.5',
            '-file', 'eagle'
        ],
        output='screen'
    )

    pose_pub = Node(
        package='visnet',
        executable='sim_camera_pose_pub.py',
        parameters=[{
            'use_world_rig': ParameterValue(use_world_rig, value_type=bool),
            'layout_radius': ParameterValue(layout_radius, value_type=float),
            'layout_height': ParameterValue(camera_height, value_type=float),
            'look_at_x': ParameterValue(look_at_x, value_type=float),
            'look_at_y': ParameterValue(look_at_y, value_type=float),
            'look_at_z': ParameterValue(look_at_z, value_type=float),
        }],
        output='screen'
    )

    drone_pose_pub = Node(
        package='visnet',
        executable='sim_target_pose_pub.py',
        parameters=[{
            'target_entity': 'drone1',
            'pose_topic': '/drone1/pose',
            'tf_child_frame': 'drone1',
            'x_offset': 0.0,
            'set_gazebo_pose': True,
            'center_x': ParameterValue(target_center_x, value_type=float),
            'center_y': ParameterValue(target_center_y, value_type=float),
            'altitude': ParameterValue(target_altitude, value_type=float),
            'amp_x': ParameterValue(target_amp_x, value_type=float),
            'amp_y': ParameterValue(target_amp_y, value_type=float),
            'vertical_amp': ParameterValue(target_vertical_amp, value_type=float),
            'angular_rate': ParameterValue(target_angular_rate, value_type=float),
        }],
        output='screen'
    )

    bird_pose_pub = Node(
        package='visnet',
        executable='sim_target_pose_pub.py',
        parameters=[{
            'target_entity': 'bird1',
            'pose_topic': '/bird1/pose',
            'tf_child_frame': 'bird1',
            'x_offset': 3.0,
            'set_gazebo_pose': True,
        }],
        output='screen'
    )

    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true',
                              description='Open RViz.'),
        DeclareLaunchArgument('world_sdf', default_value='purdue.sdf',
                              description='World SDF path or resource name.'),
        DeclareLaunchArgument('use_world_rig', default_value='true',
            description='Publish the true purdue.sdf camera extrinsics (recommended); '
                        'false = legacy configurable look-at layout below'),
        DeclareLaunchArgument('layout_radius', default_value='6.0',
                              description='Camera square half-width in meters.'),
        DeclareLaunchArgument('camera_height', default_value='10.0',
                              description='Camera height in meters.'),
        DeclareLaunchArgument('look_at_x', default_value='0.0',
                              description='Camera look-at X coordinate.'),
        DeclareLaunchArgument('look_at_y', default_value='0.0',
                              description='Camera look-at Y coordinate.'),
        DeclareLaunchArgument('look_at_z', default_value='1.4',
                              description='Camera look-at Z coordinate.'),
        DeclareLaunchArgument('target_center_x', default_value='0.0',
                              description='Trajectory center X coordinate.'),
        DeclareLaunchArgument('target_center_y', default_value='0.0',
                              description='Trajectory center Y coordinate.'),
        DeclareLaunchArgument('target_altitude', default_value='1.4',
                              description='Trajectory center altitude.'),
        DeclareLaunchArgument('target_amp_x', default_value='1.8',
                              description='Trajectory X amplitude.'),
        DeclareLaunchArgument('target_amp_y', default_value='1.2',
                              description='Trajectory Y amplitude.'),
        DeclareLaunchArgument('target_vertical_amp', default_value='0.2',
                              description='Trajectory Z amplitude.'),
        DeclareLaunchArgument('target_angular_rate', default_value='0.45',
                              description='Trajectory angular rate in rad/s.'),
        set_gz_resource_path,
        gz_sim,
        bridge,
        camera_info_bridge,
        service_bridge,
        spawn,
        spawn_bird,
        pose_pub,
        drone_pose_pub,
        bird_pose_pub,
        # rviz,
    ])
