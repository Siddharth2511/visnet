#!/usr/bin/env python3
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


def rot_to_quat_xyzw(R: np.ndarray):
    q = np.empty(4, dtype=float)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        S = (tr + 1.0) ** 0.5 * 2.0
        q[3] = 0.25 * S
        q[0] = (R[2, 1] - R[1, 2]) / S
        q[1] = (R[0, 2] - R[2, 0]) / S
        q[2] = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = (1.0 + R[0, 0] - R[1, 1] - R[2, 2]) ** 0.5 * 2.0
        q[3] = (R[2, 1] - R[1, 2]) / S
        q[0] = 0.25 * S
        q[1] = (R[0, 1] + R[1, 0]) / S
        q[2] = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = (1.0 + R[1, 1] - R[0, 0] - R[2, 2]) ** 0.5 * 2.0
        q[3] = (R[0, 2] - R[2, 0]) / S
        q[0] = (R[0, 1] + R[1, 0]) / S
        q[1] = 0.25 * S
        q[2] = (R[1, 2] + R[2, 1]) / S
    else:
        S = (1.0 + R[2, 2] - R[0, 0] - R[1, 1]) ** 0.5 * 2.0
        q[3] = (R[1, 0] - R[0, 1]) / S
        q[0] = (R[0, 2] + R[2, 0]) / S
        q[1] = (R[1, 2] + R[2, 1]) / S
        q[2] = 0.25 * S
    return q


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
    # Camera pose rotation (camera -> world): columns are world-frame axes.
    return np.column_stack([x_axis, y_axis, z_axis])


# The four rendering cameras hardcoded in worlds/purdue.sdf: model pose
# (x, y, z, yaw) plus the camera link offset expressed in the model frame.
# The published pose is the optical frame (z = boresight, x = image right,
# y = image down); the boresight is horizontal (yaw-only models).
WORLD_RIG = {
    "camera0": (10.0, 10.0, 10.0, -2.35),
    "camera1": (-10.0, 10.0, 10.0, -0.78),
    "camera2": (-10.0, -10.0, 10.0, 0.78),
    "camera3": (10.0, -10.0, 10.0, 2.35),
}
WORLD_RIG_LINK_OFFSET = np.array([0.1, 0.05, 0.05], dtype=float)


def world_rig_pose(x, y, z, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pos = np.array([x, y, z], dtype=float) + Rz @ WORLD_RIG_LINK_OFFSET
    forward = np.array([c, s, 0.0])
    right = np.array([s, -c, 0.0])
    down = np.array([0.0, 0.0, -1.0])
    R_wc = np.column_stack([right, down, forward])
    return pos, R_wc


class SimCameraPosePublisher(Node):
    def __init__(self):
        super().__init__("sim_camera_pose_pub")

        self.declare_parameter("use_world_rig", True)
        self.declare_parameter("layout_radius", 6.0)
        self.declare_parameter("layout_height", 10.0)
        self.declare_parameter("look_at_x", 0.0)
        self.declare_parameter("look_at_y", 0.0)
        self.declare_parameter("look_at_z", 1.4)

        if bool(self.get_parameter("use_world_rig").value):
            layout = {
                name: world_rig_pose(*model_pose)
                for name, model_pose in WORLD_RIG.items()
            }
        else:
            r = float(self.get_parameter("layout_radius").value)
            h = float(self.get_parameter("layout_height").value)
            target = np.array([
                float(self.get_parameter("look_at_x").value),
                float(self.get_parameter("look_at_y").value),
                float(self.get_parameter("look_at_z").value),
            ], dtype=float)
            positions = {
                "camera0": np.array([r, r, h], dtype=float),
                "camera1": np.array([-r, r, h], dtype=float),
                "camera2": np.array([-r, -r, h], dtype=float),
                "camera3": np.array([r, -r, h], dtype=float),
            }
            layout = {
                name: (pos, look_at_rotation(pos, target))
                for name, pos in positions.items()
            }

        self.camera_pose_defs = {}
        for name, (pos, R_wc) in layout.items():
            qx, qy, qz, qw = rot_to_quat_xyzw(R_wc)
            self.camera_pose_defs[name] = (
                float(pos[0]),
                float(pos[1]),
                float(pos[2]),
                qx,
                qy,
                qz,
                qw,
            )

        self.pubs = {
            name: self.create_publisher(PoseStamped, f"/{name}/pose", 10)
            for name in self.camera_pose_defs
        }
        self.tf_broadcaster = TransformBroadcaster(self)
        self.timer = self.create_timer(1.0 / 30.0, self.timer_cb)

    def timer_cb(self):
        stamp = self.get_clock().now().to_msg()
        for name, (x, y, z, qx, qy, qz, qw) in self.camera_pose_defs.items():
            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = "qualisys"
            msg.pose.position.x = x
            msg.pose.position.y = y
            msg.pose.position.z = z
            msg.pose.orientation.x = qx
            msg.pose.orientation.y = qy
            msg.pose.orientation.z = qz
            msg.pose.orientation.w = qw
            self.pubs[name].publish(msg)

            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp
            tf_msg.header.frame_id = "qualisys"
            tf_msg.child_frame_id = name
            tf_msg.transform.translation.x = x
            tf_msg.transform.translation.y = y
            tf_msg.transform.translation.z = z
            tf_msg.transform.rotation.x = qx
            tf_msg.transform.rotation.y = qy
            tf_msg.transform.rotation.z = qz
            tf_msg.transform.rotation.w = qw
            self.tf_broadcaster.sendTransform(tf_msg)


def main(args=None):
    rclpy.init(args=args)
    node = SimCameraPosePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
