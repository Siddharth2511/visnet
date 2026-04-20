#!/usr/bin/env python3
import math
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Point, PoseStamped
from rclpy.node import Node
from std_msgs.msg import ColorRGBA
from vision_msgs.msg import BoundingBox2D
from visualization_msgs.msg import Marker, MarkerArray


def quat_xyzw_to_rot(x: float, y: float, z: float, w: float) -> np.ndarray:
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ], dtype=float)


class VisDebugMarkers(Node):
    def __init__(self):
        super().__init__("vis_debug_markers")
        self.cam_names = [f"camera{i}" for i in range(4)]
        self.cam_pose = {name: None for name in self.cam_names}
        self.cam_bbox = {name: None for name in self.cam_names}
        self.target_pose = None
        self.particle_noise = np.random.default_rng(7).normal(0.0, 1.0, size=(140, 3))

        self.cam_colors = {
            "camera0": ColorRGBA(r=1.0, g=0.25, b=0.25, a=1.0),
            "camera1": ColorRGBA(r=0.20, g=0.85, b=0.20, a=1.0),
            "camera2": ColorRGBA(r=0.20, g=0.45, b=1.0, a=1.0),
            "camera3": ColorRGBA(r=1.0, g=0.70, b=0.15, a=1.0),
        }

        info_dir = Path(__file__).resolve().parent.parent / "camera_info"
        self.k_inv = {}
        for name in self.cam_names:
            with open(info_dir / f"{name}.yaml", "r", encoding="utf-8") as fs:
                cam_info = yaml.safe_load(fs)
            K = np.array(cam_info["camera_matrix"]["data"], dtype=float).reshape(3, 3)
            dist = np.array(cam_info["distortion_coefficients"]["data"], dtype=float)
            K_opt, _ = cv2.getOptimalNewCameraMatrix(K, dist, (1600, 1200), 1, (1600, 1200))
            self.k_inv[name] = np.linalg.inv(K_opt)

        for cam in self.cam_names:
            self.create_subscription(PoseStamped, f"/{cam}/pose", lambda m, c=cam: self.cam_pose_cb(m, c), 10)
            self.create_subscription(BoundingBox2D, f"/{cam}/bbox", lambda m, c=cam: self.cam_bbox_cb(m, c), 10)
        self.create_subscription(PoseStamped, "/drone1/pose", self.target_pose_cb, 10)

        self.marker_pub = self.create_publisher(MarkerArray, "/vis_debug/markers", 10)
        self.timer = self.create_timer(1.0 / 10.0, self.timer_cb)

    def cam_pose_cb(self, msg: PoseStamped, cam_name: str):
        self.cam_pose[cam_name] = msg

    def cam_bbox_cb(self, msg: BoundingBox2D, cam_name: str):
        self.cam_bbox[cam_name] = msg

    def target_pose_cb(self, msg: PoseStamped):
        self.target_pose = msg

    def _make_axis(self, frame_id: str, ns: str, marker_id: int, p0: np.ndarray, p1: np.ndarray, color: ColorRGBA, scale: float) -> Marker:
        m = Marker()
        m.header.frame_id = frame_id
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = ns
        m.id = marker_id
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.scale.x = scale
        m.scale.y = scale * 1.8
        m.scale.z = scale * 1.8
        m.color = color
        m.pose.orientation.w = 1.0

        s = Point()
        s.x, s.y, s.z = float(p0[0]), float(p0[1]), float(p0[2])
        e = Point()
        e.x, e.y, e.z = float(p1[0]), float(p1[1]), float(p1[2])
        m.points = [s, e]
        return m

    def _append_pose_axes(self, markers: list, pose: PoseStamped, base_ns: str, base_id: int, axis_len: float = 1.2):
        t = np.array([
            pose.pose.position.x,
            pose.pose.position.y,
            pose.pose.position.z,
        ], dtype=float)
        q = pose.pose.orientation
        R = quat_xyzw_to_rot(q.x, q.y, q.z, q.w)
        axis_colors = [
            ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0),
            ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0),
            ColorRGBA(r=0.0, g=0.5, b=1.0, a=1.0),
        ]
        for i in range(3):
            end = t + axis_len * R[:, i]
            markers.append(self._make_axis("qualisys", base_ns, base_id + i, t, end, axis_colors[i], scale=0.05))

    def _append_camera_particles(self, markers: list, cam_name: str):
        pose = self.cam_pose[cam_name]
        bbox = self.cam_bbox[cam_name]
        if pose is None or bbox is None:
            return
        u = float(bbox.center.position.x)
        v = float(bbox.center.position.y)
        if u < 0.0 or v < 0.0:
            return

        q = pose.pose.orientation
        R_wc = quat_xyzw_to_rot(q.x, q.y, q.z, q.w)
        c_w = np.array([pose.pose.position.x, pose.pose.position.y, pose.pose.position.z], dtype=float)
        pix = np.array([u, v, 1.0], dtype=float)
        ray_c = self.k_inv[cam_name] @ pix
        norm = np.linalg.norm(ray_c)
        if norm < 1e-9:
            return
        ray_c /= norm
        ray_w = R_wc @ ray_c
        ray_w_norm = np.linalg.norm(ray_w)
        if ray_w_norm < 1e-9:
            return
        ray_w /= ray_w_norm

        if self.target_pose is None:
            return

        target = np.array([
            self.target_pose.pose.position.x,
            self.target_pose.pose.position.y,
            self.target_pose.pose.position.z,
        ], dtype=float)
        depth = float(np.dot(target - c_w, ray_w))
        if depth < 0.5:
            depth = 0.5
        center = c_w + depth * ray_w

        pm = Marker()
        pm.header.frame_id = "qualisys"
        pm.header.stamp = self.get_clock().now().to_msg()
        pm.ns = "camera_particles"
        pm.id = 200 + int(cam_name[-1])
        pm.type = Marker.POINTS
        pm.action = Marker.ADD
        pm.pose.orientation.w = 1.0
        pm.scale.x = 0.08
        pm.scale.y = 0.08
        pm.color = self.cam_colors[cam_name]
        pm.color.a = 0.95

        spread = np.array([0.45, 0.45, 0.25], dtype=float)
        pts = center + self.particle_noise * spread
        for p in pts:
            pt = Point()
            pt.x, pt.y, pt.z = float(p[0]), float(p[1]), float(p[2])
            pm.points.append(pt)
        markers.append(pm)

    def timer_cb(self):
        markers = []
        for idx, cam in enumerate(self.cam_names):
            pose = self.cam_pose[cam]
            if pose is not None:
                self._append_pose_axes(markers, pose, base_ns=f"{cam}_axes", base_id=idx * 10, axis_len=1.5)
            self._append_camera_particles(markers, cam)

        if self.target_pose is not None:
            self._append_pose_axes(markers, self.target_pose, base_ns="drone_axes", base_id=300, axis_len=1.0)

        self.marker_pub.publish(MarkerArray(markers=markers))


def main(args=None):
    rclpy.init(args=args)
    node = VisDebugMarkers()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
