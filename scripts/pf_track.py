#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from std_msgs.msg import Header
from geometry_msgs.msg import PoseStamped
from vision_msgs.msg import BoundingBox2D
from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import Path
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
import sensor_msgs_py.point_cloud2 as pc2

import numpy as np
from functools import partial
import yaml, json, cv2
from pathlib import Path as FsPath

from lienp.SE3 import SE3
from lienp.SO3 import SO3
import pf_utils
from pf_utils import TargetTrack
from camera import CamGroup
cam_names = [
    "camera0",
    "camera1",
    "camera2",
    "camera3",
    ]
info_dir = FsPath(__file__).resolve().parent.parent / "camera_info"
with open(info_dir / 'camera_mocap_poses.json', 'r') as fs:
    camera_mocap_poses = json.load(fs)

cam_rel_poses = []
cam_mocap_init_poses = []
cam_params = []
cam_image_sizes = []
for name in cam_names:
    with open(info_dir / f'{name}.yaml', 'r') as fs:
        cam_info = yaml.safe_load(fs)
    with open(info_dir / f"{name}_mocap_calib.json") as fs:
        calib_info = json.load(fs)
    R_rel = np.array(calib_info['R'])
    c_rel = np.array(calib_info['c'])
    T_rel = SE3(R=R_rel, c=c_rel)
    mocap_pose = np.array(camera_mocap_poses[name])
    R_mocap = mocap_pose[0:3, 0:3]
    t_mocap = mocap_pose[0:3, 3].reshape(-1)
    # Match mocap_cam_node convention exactly:
    #   q -> R^T and c = position from /cameraX/pose
    T_mocap = SE3(R=R_mocap.T, c=t_mocap)
    K = np.array(cam_info["camera_matrix"]["data"])
    cam_dist = np.array(cam_info["distortion_coefficients"]["data"])
    img_size = (int(cam_info["image_width"]), int(cam_info["image_height"]))
    K_opt, dist_valid_roi = cv2.getOptimalNewCameraMatrix(
        K.reshape(3, 3), cam_dist, img_size, 1, img_size
    )
    cam_rel_poses.append(T_rel)
    cam_mocap_init_poses.append(T_mocap)
    cam_params.append(K_opt)
    cam_image_sizes.append((int(cam_info["image_width"]), int(cam_info["image_height"])))
cam_k_inv = [np.linalg.inv(k.reshape(3, 3)) for k in cam_params]

class Tracker(Node):
    def __init__(self):
        super().__init__('pf_tracker')

        # Lower-latency tuning.
        self.n_particles = 450
        self.assoc_sigma = 20.0
        self.meas_sigma = 18.0
        self.process_sigma = 0.24
        self.process_pos_sigma = 0.06
        self.init_pos_sigma = np.array([0.8, 0.8, 0.4])
        self.init_vel_sigma = 0.10
        self.min_bootstrap_cams = 2
        self.min_update_cams = 1
        self.bootstrap_window = 4
        self.bootstrap_samples = []
        self.divergence_reset_dist = 1.2
        self.anchor_blend = 0.55
        self.anchor_outlier_dist = 4.5
        self.update_rate_hz = 20.0
        self.viz_rate_hz = 10.0
        self.viz_divider = max(1, int(round(self.update_rate_hz / self.viz_rate_hz)))
        self.update_step = 0
        self.nominal_dt = 1.0 / self.update_rate_hz
        self.last_timer_s = None
        self.state_bounds_min = np.array([-20.0, -20.0, 0.2], dtype=float)
        self.state_bounds_max = np.array([20.0, 20.0, 6.0], dtype=float)
        self.max_speed = 4.0
        self.cam_name_to_idx = {name: idx for idx, name in enumerate(cam_names)}
        self.sensor_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.viz_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.declare_parameter('apply_rel_calib', False)
        self.apply_rel_calib = self.get_parameter('apply_rel_calib').get_parameter_value().bool_value

        self.bbox_subs_ = {name: None for name in cam_names}
        self.bbox_msmts_ = {name: None for name in cam_names}
        self.cam_pose_subs_ = {name: None for name in cam_names}
        self.tracks = []
        if self.apply_rel_calib:
            self.cam_rel_poses = list(cam_rel_poses)
        else:
            self.cam_rel_poses = [SE3(R=np.eye(3), c=np.zeros(3)) for _ in cam_names]
        self.cam_poses = [
            self.cam_rel_poses[i] @ cam_mocap_init_poses[i]
            for i in range(len(cam_names))
        ]

        self.path_pose_buffers = [[]]
        self.path_buffer_len = 120
        self.truth_path = []
        self.truth_path_buffer_len = 120

        path_pub_0 = self.create_publisher(Path,"/drone1/path", 10)
        self.truth_path_pub = self.create_publisher(Path, "/drone1/path_truth", 10)
        cloud_pub_0 = self.create_publisher(PointCloud2, "/drone1/cloud", self.viz_qos)
        self.marker_pub = self.create_publisher(MarkerArray, "/drone1/particle_markers", self.viz_qos)
        # RViz default marker-array topic fallback. Publishing both avoids
        # display-config mismatch issues and makes visualization robust.
        self.marker_pub_rviz = self.create_publisher(MarkerArray, "/visualization_marker_array", self.viz_qos)
        self.cam_cloud_pubs = [
            self.create_publisher(PointCloud2, f"/drone1/cloud_camera{idx}", self.viz_qos)
            for idx in range(len(cam_names))
        ]
        self.truth_pose_sub = self.create_subscription(
            PoseStamped, "/drone1/pose", self.truth_pose_cb, self.sensor_qos
        )
        for name in cam_names:
            self.bbox_subs_[name] = self.create_subscription(
                BoundingBox2D,
                f'/{name}/bbox',
                partial(self.bbox_sub_cb, cam_name=name),
                self.sensor_qos
            )
            self.cam_pose_subs_[name] = self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                partial(self.cam_pose_cb, cam_name=name),
                self.sensor_qos
            )
        self.cam_group = CamGroup(cam_params, self.cam_poses, cam_image_sizes)
        self.path_pubs = [path_pub_0]
        self.cloud_pubs = [cloud_pub_0]
        self.pf_timer = self.create_timer(1.0 / self.update_rate_hz, self.timer_cb)

    def bbox_sub_cb(self, msg: BoundingBox2D, cam_name):
        self.bbox_msmts_[cam_name] = np.array([[msg.center.position.x, msg.center.position.y, 1]])

    def cam_pose_cb(self, msg: PoseStamped, cam_name):
        idx = self.cam_name_to_idx[cam_name]
        pos = msg.pose.position
        ori = msg.pose.orientation
        c = np.array([pos.x, pos.y, pos.z], dtype=float)
        # Match mocap_cam_node convention exactly.
        q = np.array([ori.w, ori.x, ori.y, ori.z], dtype=float)
        R_mocap = SO3.from_quat(q).T
        T_mocap = SE3(R=R_mocap, c=c)
        self.cam_poses[idx] = self.cam_rel_poses[idx] @ T_mocap
        self.cam_group.update_poses(self.cam_poses)

    def truth_pose_cb(self, msg: PoseStamped):
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose = msg.pose
        self.truth_path.append(pose)
        if len(self.truth_path) > self.truth_path_buffer_len:
            self.truth_path.pop(0)

        path = Path()
        path.header.frame_id = 'qualisys'
        path.header.stamp = self.get_clock().now().to_msg()
        path.poses = list(self.truth_path)
        self.truth_path_pub.publish(path)

    def _bootstrap_state_from_bboxes(self):
        valid = []
        for idx, name in enumerate(cam_names):
            msmt = self.bbox_msmts_[name]
            if msmt is None:
                continue
            if not self._is_valid_msmt(msmt[0], idx):
                continue
            u, v = msmt[0, 0], msmt[0, 1]
            valid.append((idx, np.array([u, v, 1.0])))

        if len(valid) < 2:
            return None

        A = np.zeros((3, 3))
        b = np.zeros(3)
        for cam_idx, pix_h in valid:
            ray_cam = cam_k_inv[cam_idx] @ pix_h
            ray_cam = ray_cam / np.linalg.norm(ray_cam)

            T = self.cam_poses[cam_idx]
            R = T.R
            cam_center_world = T.c.reshape(3)
            ray_world = R.T @ ray_cam
            ray_world = ray_world / np.linalg.norm(ray_world)

            P = np.eye(3) - np.outer(ray_world, ray_world)
            A += P
            b += P @ cam_center_world

        if np.linalg.matrix_rank(A) < 3:
            # Fallback for near-degenerate geometry (common with only 2 cameras):
            # estimate as average midpoint of closest points between camera rays.
            if len(valid) < 2:
                return None
            mids = []
            for i in range(len(valid)):
                for j in range(i + 1, len(valid)):
                    cam_i, pix_i = valid[i]
                    cam_j, pix_j = valid[j]

                    ri_cam = cam_k_inv[cam_i] @ pix_i
                    rj_cam = cam_k_inv[cam_j] @ pix_j
                    ri_cam = ri_cam / np.linalg.norm(ri_cam)
                    rj_cam = rj_cam / np.linalg.norm(rj_cam)

                    Ti = self.cam_poses[cam_i]
                    Tj = self.cam_poses[cam_j]
                    oi = Ti.c.reshape(3)
                    oj = Tj.c.reshape(3)
                    ui = Ti.R.T @ ri_cam
                    uj = Tj.R.T @ rj_cam
                    ui = ui / np.linalg.norm(ui)
                    uj = uj / np.linalg.norm(uj)

                    w0 = oi - oj
                    a = float(np.dot(ui, ui))
                    b = float(np.dot(ui, uj))
                    c = float(np.dot(uj, uj))
                    d = float(np.dot(ui, w0))
                    e = float(np.dot(uj, w0))
                    den = a * c - b * b
                    if abs(den) < 1e-9:
                        continue
                    si = (b * e - c * d) / den
                    sj = (a * e - b * d) / den
                    pi = oi + si * ui
                    pj = oj + sj * uj
                    mids.append(0.5 * (pi + pj))

            if len(mids) == 0:
                return None
            return np.mean(np.array(mids), axis=0)

        return np.linalg.solve(A, b)

    def timer_cb(self):
        # self.get_logger().info(f'{self.bbox_msmts_}')
        now_s = self.get_clock().now().nanoseconds * 1e-9
        if self.last_timer_s is None:
            dt = self.nominal_dt
        else:
            dt = float(np.clip(now_s - self.last_timer_s, 1e-3, 0.2))
        self.last_timer_s = now_s

        z = [self.bbox_msmts_[name] for name in cam_names]
        valid_cams = 0
        for cam_idx, msmt in enumerate(z):
            if msmt is None:
                continue
            if self._is_valid_msmt(msmt[0], cam_idx):
                valid_cams += 1

        if len(self.tracks) == 0:
            if valid_cams < self.min_bootstrap_cams:
                self._publish_empty_clouds()
                return
            x0 = self._bootstrap_state_from_bboxes()
            if x0 is None:
                self._publish_empty_clouds()
                return
            self.bootstrap_samples.append((now_s, x0))
            if len(self.bootstrap_samples) < self.bootstrap_window:
                self._publish_empty_clouds()
                return

            if len(self.bootstrap_samples) > self.bootstrap_window:
                self.bootstrap_samples.pop(0)

            pos_samples = np.array([s[1] for s in self.bootstrap_samples])
            t0, p0 = self.bootstrap_samples[0]
            t1, p1 = self.bootstrap_samples[-1]
            dt = max(t1 - t0, 1e-3)
            v0 = (p1 - p0) / dt
            v0 = np.clip(v0, -3.0, 3.0)
            x_init = np.median(pos_samples, axis=0)

            track = TargetTrack(n_particles=self.n_particles, x0=x_init, label=1)
            track.particles[:, 0:3] = x_init + np.random.normal(0.0, self.init_pos_sigma, size=(track.n_particles, 3))
            track.particles[:, 3:6] = v0 + np.random.normal(0.0, self.init_vel_sigma, size=(track.n_particles, 3))
            track.mean_state = np.hstack([x_init, v0])
            self.tracks.append(track)
            self.bootstrap_samples = []
            self.get_logger().info(
                f'PF bootstrap x0={np.round(x_init, 3).tolist()} '
                f'v0={np.round(v0, 3).tolist()} using {valid_cams} cameras'
            )
            return
        # if z[0] is not None:
        anchor_pos = None
        if valid_cams >= 3:
            anchor_pos = self._bootstrap_state_from_bboxes()
        self.update_step += 1
        publish_viz = (self.update_step % self.viz_divider) == 0
        self.run_pf(z, dt, anchor_pos, publish_viz=publish_viz)

    def run_pf(self, z, dt, anchor_pos=None, publish_viz=True):
        mean_states = np.array([track.mean_state[0:3] for track in self.tracks])
        mean_hypo = self.cam_group.get_group_measurement(
            mean_states, labels=np.ones(mean_states.shape[0])
        )
        # print(mean_states)
        z_a = []
        for cam_idx, (z_m, mean_hypo_m) in enumerate(zip(z, mean_hypo)):
            if z_m is None:
                z_m = np.array([[-1, -1, -1]])
            elif not self._is_valid_msmt(z_m[0], cam_idx):
                z_m = np.array([[-1, -1, -1]])
            # print("z_m: {} hypo_m: {}".format(z_m, mean_hypo_m))
            z_a_m, _ = pf_utils.msmt_association(z_m, mean_hypo_m, sigma=self.assoc_sigma)
            z_a.append(z_a_m)
        
        for i, track in enumerate(self.tracks):
            msmt = [z_a_m[i] for z_a_m in z_a]
            valid_msmt_count = 0
            for zi in msmt:
                if (zi[0] >= 0.0) and (zi[1] >= 0.0) and np.isfinite(zi[0]) and np.isfinite(zi[1]):
                    valid_msmt_count += 1

            if valid_msmt_count < self.min_update_cams:
                # Hold mode: keep particles near latest belief and damp velocity
                # to avoid unbounded dead-reckoning drift.
                particles = np.array(track.particles, copy=True)
                particles[:, 3:6] *= 0.55
                weights = np.ones(track.n_particles, dtype=float) / track.n_particles
                cam_weights = [weights.copy() for _ in range(len(cam_names))]
            else:
                particles = pf_utils.dynamics_d(
                    track.particles,
                    sigma=self.process_sigma,
                    dt=dt,
                    pos_sigma=self.process_pos_sigma,
                )
                hypo = pf_utils.observe_fn(self.cam_group, particles)
                cam_weights = pf_utils.per_camera_weight_fn(msmt=msmt, hypo=hypo, sigma=self.meas_sigma)
                weights = pf_utils.weight_fn(msmt=msmt, hypo=hypo, sigma=self.meas_sigma)

            particles[:, 0:3] = np.clip(
                particles[:, 0:3], self.state_bounds_min.reshape(1, 3), self.state_bounds_max.reshape(1, 3)
            )
            particles[:, 3:6] = np.clip(particles[:, 3:6], -self.max_speed, self.max_speed)
            vis_weights = np.array(weights, copy=True)
            track.update(weights, particles)
            track.mean_state[0:3] = np.clip(track.mean_state[0:3], self.state_bounds_min, self.state_bounds_max)
            track.mean_state[3:6] = np.clip(track.mean_state[3:6], -self.max_speed, self.max_speed)

            if anchor_pos is not None and np.all(np.isfinite(anchor_pos)):
                delta = anchor_pos - track.mean_state[0:3]
                delta_norm = float(np.linalg.norm(delta))
                if delta_norm <= self.anchor_outlier_dist:
                    if delta_norm > self.divergence_reset_dist:
                        # Hard reset when PF diverges too far from geometric multi-camera estimate.
                        track.particles[:, 0:3] += delta.reshape(1, 3)
                        track.mean_state[0:3] = anchor_pos
                        track.particles[:, 3:6] *= 0.6
                    else:
                        # Continuous correction removes visible "catch-up" lag.
                        corr = self.anchor_blend * delta
                        track.particles[:, 0:3] += corr.reshape(1, 3)
                        track.mean_state[0:3] += corr
                track.particles[:, 0:3] = np.clip(
                    track.particles[:, 0:3], self.state_bounds_min.reshape(1, 3), self.state_bounds_max.reshape(1, 3)
                )
                track.mean_state[0:3] = np.clip(track.mean_state[0:3], self.state_bounds_min, self.state_bounds_max)

            if i >= len(self.path_pose_buffers):
                self.path_pose_buffers.append([])

            now_msg = self.get_clock().now().to_msg()
            pose = PoseStamped()
            pose.header.frame_id = 'qualisys'
            pose.header.stamp = now_msg
            pose.pose.position.x = float(track.mean_state[0])
            pose.pose.position.y = float(track.mean_state[1])
            pose.pose.position.z = float(track.mean_state[2])
            self.path_pose_buffers[i].append(pose)
            if len(self.path_pose_buffers[i]) > self.path_buffer_len:
                self.path_pose_buffers[i].pop(0)

            path = Path()
            path.header.frame_id = 'qualisys'
            path.header.stamp = now_msg
            path.poses = list(self.path_pose_buffers[i])
            self.path_pubs[i].publish(path)

            if publish_viz:
                cloud = self._build_posterior_cloud(particles, vis_weights)
                self.cloud_pubs[i].publish(cloud)
                for cam_idx, cam_w in enumerate(cam_weights):
                    cam_cloud = self._build_posterior_cloud(particles, cam_w)
                    self.cam_cloud_pubs[cam_idx].publish(cam_cloud)
                self._publish_particle_markers(particles, vis_weights, cam_weights)

    def _is_valid_msmt(self, msmt, cam_idx):
        u, v = float(msmt[0]), float(msmt[1])
        if not np.isfinite(u) or not np.isfinite(v):
            return False
        width, height = cam_image_sizes[cam_idx]
        return 0.0 <= u < width and 0.0 <= v < height

    def _build_posterior_cloud(self, particles, weights):
        weights = np.asarray(weights, dtype=float)
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='weight', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        header = Header(frame_id='qualisys', stamp=self.get_clock().now().to_msg())
        keep_n = min(220, len(weights))
        if keep_n <= 0:
            return pc2.create_cloud(header, fields, [])
        # Weighted sampling without replacement keeps cloud diversity visible
        # and avoids rendering only the top-k mode particles.
        w = pf_utils.safe_normalize_weights(weights)
        idx = np.random.choice(len(weights), size=keep_n, replace=False, p=w)
        w_sel = np.asarray(w[idx], dtype=float)
        if keep_n == 1:
            w_vis = np.array([1.0], dtype=float)
        else:
            w_vis = np.zeros_like(w_sel, dtype=float)
            w_vis[np.argsort(w_sel)] = np.linspace(0.05, 1.0, keep_n)
        points = [
            (
                float(particles[j, 0]),
                float(particles[j, 1]),
                float(particles[j, 2]),
                float(w_vis[k]),
            )
            for k, j in enumerate(idx)
        ]
        return pc2.create_cloud(header, fields, points)

    def _publish_empty_clouds(self):
        empty = self._build_posterior_cloud(np.zeros((0, 7), dtype=float), np.array([], dtype=float))
        for pub in self.cloud_pubs:
            pub.publish(empty)
        for pub in self.cam_cloud_pubs:
            pub.publish(empty)
        self._publish_particle_markers(np.zeros((0, 7), dtype=float), np.array([], dtype=float), [np.array([], dtype=float) for _ in cam_names])

    def _marker_points(self, particles, weights, keep_n):
        weights = np.asarray(weights, dtype=float)
        keep_n = min(int(keep_n), len(weights))
        if keep_n <= 0:
            return []
        if keep_n == len(weights):
            idx = np.arange(len(weights))
        else:
            w = pf_utils.safe_normalize_weights(weights)
            idx = np.random.choice(len(weights), size=keep_n, replace=False, p=w)
        pts = []
        for j in idx:
            p = Point()
            p.x = float(particles[j, 0])
            p.y = float(particles[j, 1])
            p.z = float(particles[j, 2])
            pts.append(p)
        return pts

    def _make_points_marker(self, marker_id, ns, points, rgba, size):
        m = Marker()
        m.header.frame_id = "qualisys"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = ns
        m.id = int(marker_id)
        m.type = Marker.POINTS
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = float(size)
        m.scale.y = float(size)
        m.color.r = float(rgba[0])
        m.color.g = float(rgba[1])
        m.color.b = float(rgba[2])
        m.color.a = float(rgba[3])
        m.points = points
        return m

    def _publish_particle_markers(self, particles, fused_weights, cam_weights):
        markers = []
        fused_pts = self._marker_points(particles, fused_weights, keep_n=220)
        markers.append(self._make_points_marker(
            marker_id=0,
            ns="pf_particles",
            points=fused_pts,
            rgba=(1.0, 0.2, 0.2, 0.90),
            size=0.07,
        ))

        cam_colors = [
            (1.0, 0.25, 0.25, 0.90),
            (0.20, 0.90, 0.20, 0.90),
            (0.20, 0.50, 1.00, 0.90),
            (1.00, 0.75, 0.20, 0.90),
        ]
        for cam_idx, w in enumerate(cam_weights):
            cam_pts = self._marker_points(particles, w, keep_n=100)
            markers.append(self._make_points_marker(
                marker_id=10 + cam_idx,
                ns=f"pf_particles_cam{cam_idx}",
                points=cam_pts,
                rgba=cam_colors[cam_idx % len(cam_colors)],
                size=0.055,
            ))

        msg = MarkerArray(markers=markers)
        self.marker_pub.publish(msg)
        self.marker_pub_rviz.publish(msg)

def main():
    rclpy.init(args=None)

    pf_tracker = Tracker()

    rclpy.spin(pf_tracker)

    pf_tracker.destroy_node()
    rclpy.shutdown()

if __name__=='__main__':
    main()
