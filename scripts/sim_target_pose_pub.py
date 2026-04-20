#!/usr/bin/env python3
import math

import rclpy
from geometry_msgs.msg import Pose, PoseStamped, TransformStamped
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class SimTargetPosePublisher(Node):
    def __init__(self):
        super().__init__("sim_target_pose_pub")
        self.declare_parameter("target_entity", "x500")
        self.declare_parameter("pose_topic", "/drone1/pose")
        self.declare_parameter("tf_child_frame", "drone1")
        self.declare_parameter("x_offset", 0.0)
        self.declare_parameter("set_gazebo_pose", True)
        self.declare_parameter("center_x", 0.0)
        self.declare_parameter("center_y", 0.0)
        self.declare_parameter("altitude", 1.4)
        self.declare_parameter("amp_x", 1.8)
        self.declare_parameter("amp_y", 1.2)
        self.declare_parameter("vertical_amp", 0.2)
        self.declare_parameter("angular_rate", 0.45)
        self.declare_parameter("y_phase", 0.6)
        self.declare_parameter("vertical_rate_scale", 0.35)
        self.target_entity = self.get_parameter("target_entity").get_parameter_value().string_value
        self.pose_topic = self.get_parameter("pose_topic").get_parameter_value().string_value
        self.tf_child_frame = self.get_parameter("tf_child_frame").get_parameter_value().string_value
        self.x_offset = self.get_parameter("x_offset").get_parameter_value().double_value
        self.set_gazebo_pose = self.get_parameter("set_gazebo_pose").get_parameter_value().bool_value
        self.center_x = self.get_parameter("center_x").get_parameter_value().double_value
        self.center_y = self.get_parameter("center_y").get_parameter_value().double_value
        self.altitude = self.get_parameter("altitude").get_parameter_value().double_value
        self.amp_x = self.get_parameter("amp_x").get_parameter_value().double_value
        self.amp_y = self.get_parameter("amp_y").get_parameter_value().double_value
        self.vertical_amp = self.get_parameter("vertical_amp").get_parameter_value().double_value
        self.angular_rate = self.get_parameter("angular_rate").get_parameter_value().double_value
        self.y_phase = self.get_parameter("y_phase").get_parameter_value().double_value
        self.vertical_rate_scale = self.get_parameter("vertical_rate_scale").get_parameter_value().double_value

        self.pub = self.create_publisher(PoseStamped, self.pose_topic, 10)
        self.set_pose_client = self.create_client(SetEntityPose, "/world/purdue/set_pose")
        self.entity = Entity()
        # Name-only targeting: avoid forcing id=0 (world), which causes
        # "[Err] Unable to update pose for entity id:[0], name[x500]".
        self.entity.name = self.target_entity
        self.entity.type = Entity.MODEL
        self.pending_future = None
        self._set_pose_warned = False
        self._set_pose_fail_count = 0
        self.tf_broadcaster = TransformBroadcaster(self)
        self.timer = self.create_timer(1.0 / 30.0, self.timer_cb)

    def timer_cb(self):
        t = self.get_clock().now().nanoseconds * 1e-9
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "qualisys"
        # Figure-8 motion centered at the configured XY position.
        theta = self.angular_rate * t
        msg.pose.position.x = self.center_x + self.x_offset + self.amp_x * math.sin(theta)
        msg.pose.position.y = self.center_y + self.amp_y * math.sin(2.0 * theta + self.y_phase)
        msg.pose.position.z = self.altitude + self.vertical_amp * math.sin(self.vertical_rate_scale * theta)

        vx = self.amp_x * self.angular_rate * math.cos(theta)
        vy = 2.0 * self.amp_y * self.angular_rate * math.cos(2.0 * theta + self.y_phase)
        yaw = math.atan2(vy, vx)
        half = yaw * 0.5
        msg.pose.orientation.x = 0.0
        msg.pose.orientation.y = 0.0
        msg.pose.orientation.z = math.sin(half)
        msg.pose.orientation.w = math.cos(half)
        self.pub.publish(msg)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = msg.header.stamp
        tf_msg.header.frame_id = "qualisys"
        tf_msg.child_frame_id = self.tf_child_frame
        tf_msg.transform.translation.x = msg.pose.position.x
        tf_msg.transform.translation.y = msg.pose.position.y
        tf_msg.transform.translation.z = msg.pose.position.z
        tf_msg.transform.rotation.x = msg.pose.orientation.x
        tf_msg.transform.rotation.y = msg.pose.orientation.y
        tf_msg.transform.rotation.z = msg.pose.orientation.z
        tf_msg.transform.rotation.w = msg.pose.orientation.w
        self.tf_broadcaster.sendTransform(tf_msg)

        if not self.set_gazebo_pose:
            return

        if self.pending_future is not None and self.pending_future.done():
            try:
                resp = self.pending_future.result()
                if resp is not None and resp.success:
                    self._set_pose_fail_count = 0
                    self._set_pose_warned = False
                else:
                    self._set_pose_fail_count += 1
                    if (self._set_pose_fail_count % 60) == 0:
                        self.get_logger().warn(
                            f"SetEntityPose not successful yet; retrying until {self.target_entity} is available in Gazebo."
                        )
            except Exception as exc:
                self._set_pose_fail_count += 1
                if (self._set_pose_fail_count % 60) == 0:
                    self.get_logger().warn(f"SetEntityPose call failed ({exc}); retrying.")
            self.pending_future = None

        if not self.set_gazebo_pose or (not self.set_pose_client.service_is_ready()):
            return
        if self.pending_future is not None and not self.pending_future.done():
            return

        req = SetEntityPose.Request()
        req.entity = self.entity
        req.pose = Pose()
        req.pose.position = msg.pose.position
        req.pose.orientation = msg.pose.orientation
        try:
            self.pending_future = self.set_pose_client.call_async(req)
        except Exception as exc:
            self._set_pose_fail_count += 1
            if (self._set_pose_fail_count % 60) == 0:
                self.get_logger().warn(f"SetEntityPose async call error ({exc}); retrying.")


def main(args=None):
    rclpy.init(args=args)
    node = SimTargetPosePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
