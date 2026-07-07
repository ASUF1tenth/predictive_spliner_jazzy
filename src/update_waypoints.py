#!/usr/bin/env python3

import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rcl_interfaces.msg import SetParametersResult, ParameterDescriptor, FloatingPointRange

from nav_msgs.msg import Odometry
from f110_msgs.msg import WpntArray
from visualization_msgs.msg import MarkerArray, Marker
from std_msgs.msg import String


class UpdateWaypoints(Node):
    """
    Update the scaled waypoints to get a better estimate of one's position
    and speed. Since this has to be done fast, it is done in the callbacks.
    """

    def __init__(self):
        super().__init__('waypoint_updater')

        self.qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        # --- Parameters -------------------------------------------------
        speed_offset_range = FloatingPointRange(from_value=-1.0, to_value=1.0, step=0.0)
        speed_offset_descriptor = ParameterDescriptor(floating_point_range=[speed_offset_range])

        self.declare_parameter('update_waypoints', True)
        self.declare_parameter('speed_offset', 0.0, speed_offset_descriptor)
        self.update_waypoints = self.get_parameter('update_waypoints').value
        self.speed_offset = self.get_parameter('speed_offset').value

        # Dynamic callback
        self.add_on_set_parameters_callback(self.parameter_update_cb)

        # --- State --------------------------------------------------
        self.state = "GB_TRACK"
        self.hysteresis_time = 2.0  # s
        self.gb_track_start_time = None
        self.max_speed_scaled = 10.0  # m/s

        # Callback data
        self.wpnts_scaled_msg = WpntArray()
        self.wpnts_updated_msg = WpntArray()
        self.s_points_array = np.array([])
        self.global_wpnts_msg = None

        # Adaptive rate would be nice
        self.loop_rate = 1.0  # Hz

        # --- Subscribers -------------------------------------------------
        self.create_subscription( Odometry, "/car_state/odom_frenet", self.odom_cb, self.qos)
        self.create_subscription( String, "/state_machine", self.state_machine_cb, self.qos)

        # --- Publishers ---------------------------------------------------
        self.wpnts_updated_pub = self.create_publisher( WpntArray, "/global_waypoints_updated", self.qos)
        self.marker_pub = self.create_publisher( MarkerArray, "/updated_waypoints_marker", self.qos)

        # --- Bootstrap (rospy.wait_for_message equivalent) ---------------
        # rclpy has no blocking wait_for_message on a spinning node, so we
        # use one-shot subscriptions that tear themselves down after the
        # first message, mirroring the ROS1 startup-blocking behavior.
        self.get_logger().info("[Update Wpnts] Update Wpnts waiting...")
        self._scaled_ready = False
        self._global_ready = False
        self._bootstrap_scaled_sub = self.create_subscription(WpntArray, "/global_waypoints_scaled", self._bootstrap_scaled_cb, self.qos)
        self._bootstrap_global_sub = self.create_subscription(WpntArray, "/global_waypoints", self._bootstrap_global_cb, self.qos)

        # --- Main loop -----------------------------------------------------
        self.timer = self.create_timer(1.0 / self.loop_rate, self.loop_cb)

    def parameter_update_cb(self, params):
        """Processes runtime param adjustments from tools like rqt or ros2 param."""
        for param in params:
            if param.name == 'update_waypoints':
                self.update_waypoints = param.value
            elif param.name == 'speed_offset':
                self.speed_offset = param.value
        self.get_logger().info(
            f"[Update Wpnts] Live Sync -> update_waypoints: {self.update_waypoints}, speed_offset: {self.speed_offset}"
        )
        return SetParametersResult(successful=True)

    ### Bootstrap callbacks (one-shot, mimic wait_for_message) ###
    def _bootstrap_scaled_cb(self, data: WpntArray):
        if self._scaled_ready:
            return
        self.wpnts_scaled_msg = data
        self.wpnts_updated_msg = data
        self.s_points_array = np.array([wpnt.s_m for wpnt in data.wpnts])
        self._scaled_ready = True
        self.destroy_subscription(self._bootstrap_scaled_sub)
        self._check_ready()

    def _bootstrap_global_cb(self, data: WpntArray):
        if self._global_ready:
            return
        if len(data.wpnts) > 0:
            self.global_wpnts_msg = data
        self.max_speed_scaled = max([w.vx_mps for w in data.wpnts])
        self._global_ready = True
        self.destroy_subscription(self._bootstrap_global_sub)
        self._check_ready()

    def _check_ready(self):
        if self._scaled_ready and self._global_ready:
            self.get_logger().info("[Update Wpnts] Update Wpnts ready!")

    ### Callbacks ###
    def state_machine_cb(self, data: String):
        self.state = data.data
        if self.state == "GB_TRACK" and self.gb_track_start_time is None:
            self.gb_track_start_time = time.time()
        elif self.state != "GB_TRACK":
            self.gb_track_start_time = None

    def odom_cb(self, data: Odometry):
        car_odom = data
        if self.update_waypoints:
            if self.s_points_array.any():
                ego_position = car_odom.pose.pose.position.x
                ego_speed = car_odom.twist.twist.linear.x
                ego_approx_indx = int(np.abs(self.s_points_array - ego_position).argmin())
                # Hysteresis added to prevent the waypoints from being updated too soon after switching to GB_TRACK
                if (self.state == "GB_TRACK" and self.gb_track_start_time is not None and time.time() - self.gb_track_start_time >= self.hysteresis_time):
                    target_speed = ego_speed + self.speed_offset
                    self.wpnts_updated_msg.wpnts[ego_approx_indx].vx_mps = target_speed
                    
                    if ego_approx_indx == 0 or ego_approx_indx == (len(self.wpnts_updated_msg.wpnts) - 1):
                        # First and last waypoint are the same
                        self.wpnts_updated_msg.wpnts[0].vx_mps = target_speed
                        self.wpnts_updated_msg.wpnts[-1].vx_mps = target_speed

    ### Helper functions ###
    def visualize_waypoints(self):
        marker_array = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for i in range(len(self.wpnts_updated_msg.wpnts)):
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = stamp
            marker.id = i
            marker.type = Marker.CYLINDER

            marker.pose.position.x = self.wpnts_updated_msg.wpnts[i].x_m
            marker.pose.position.y = self.wpnts_updated_msg.wpnts[i].y_m

            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.1
            marker.scale.y = 0.1
            marker.scale.z = self.wpnts_updated_msg.wpnts[i].vx_mps / self.max_speed_scaled
            marker.pose.position.z = marker.scale.z / 2

            marker.color.a = 1.0
            marker.color.g = 1.0

            marker_array.markers.append(marker)

        self.marker_pub.publish(marker_array)

    ### Main loop (timer callback) ###
    def loop_cb(self):
        """
        Publish the updated waypoints and visualize them.
        """
        if not (self._scaled_ready and self._global_ready):
            # Still waiting on bootstrap messages -- mirrors the ROS1
            # wait_for_message() gate at the top of loop().
            return

        self.wpnts_updated_msg.header.stamp = self.get_clock().now().to_msg()
        self.wpnts_updated_pub.publish(self.wpnts_updated_msg)
        self.visualize_waypoints()


def main(args=None):
    rclpy.init(args=args)
    node = UpdateWaypoints()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    """
    <Lets update the waypoints to make better predictions!>
    """
    main()
