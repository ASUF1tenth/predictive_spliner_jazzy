#!/usr/bin/env python3

import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from std_msgs.msg import String, Bool, Header
from nav_msgs.msg import Odometry
from f110_msgs.msg import Wpnt, WpntArray, Obstacle, ObstacleArray


class DummyFullGraphPublisher(Node):
    def __init__(self):
        super().__init__('dummy_full_graph_publisher')

        self.qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        # --- Build one shared circular "track" used for every waypoint topic ---
        self.n_points = 200
        self.radius = 10.0
        self.track_length = 2 * math.pi * self.radius
        self.wpnts_msg = self._make_circular_wpnts()

        # --- Publishers matching every external input the graph subscribes to ---
        self.global_wpnts_pub = self.create_publisher(WpntArray, '/global_waypoints', self.qos)
        self.global_wpnts_scaled_pub = self.create_publisher(WpntArray, '/global_waypoints_scaled', self.qos)
        self.local_wpnts_pub = self.create_publisher(WpntArray, '/local_waypoints', self.qos)
        self.obstacles_pub = self.create_publisher(ObstacleArray, '/perception/obstacles', self.qos)
        self.odom_pub = self.create_publisher(Odometry, '/car_state/odom_frenet', self.qos)
        self.state_pub = self.create_publisher(String, '/state_machine', self.qos)
        self.ot_section_pub = self.create_publisher(Bool, '/ot_section_check', self.qos)

        # --- Simple moving state for ego + opponent, in Frenet s/d ---
        self.ego_s = 0.0
        self.ego_speed = 3.0  # m/s
        self.opp_s = 5.0      # opponent starts 5m ahead
        self.opp_speed = 2.5  # m/s, slower than ego -> ego catches up -> triggers OT logic
        self.opp_d = 0.0

        self.dt = 0.05
        self.timer = self.create_timer(self.dt, self._tick)

        # Waypoint topics don't need to change every tick -- publish them on a
        # slower timer, same as a real global-waypoints publisher would (mostly static).
        self.wpnt_timer = self.create_timer(1.0, self._publish_waypoints)

        self.get_logger().info(
            '[Dummy Full Graph Pub] Publishing synthetic track + opponent + ego state '
            'for full predictive_spliner integration test.'
        )

    def _make_circular_wpnts(self) -> WpntArray:
        msg = WpntArray()
        msg.header = Header(frame_id='map')
        wpnts = []
        for i in range(self.n_points + 1):  # +1: repeat first point as last (matches race_stack convention)
            theta = 2 * math.pi * (i % self.n_points) / self.n_points
            s = self.track_length * (i / self.n_points)
            x = self.radius * math.cos(theta)
            y = self.radius * math.sin(theta)
            psi = theta + math.pi / 2  # tangent direction
            kappa = 1.0 / self.radius  # constant curvature for a circle

            w = Wpnt()
            w.id = i
            w.s_m = float(s)
            w.x_m = float(x)
            w.y_m = float(y)
            w.psi_rad = float(psi)
            w.vx_mps = 5.0
            w.d_left = 1.5
            w.d_right = 1.5
            w.d_m = 0.0
            w.kappa_radpm = float(kappa)
            wpnts.append(w)
        msg.wpnts = wpnts
        return msg

    def _publish_waypoints(self):
        stamp = self.get_clock().now().to_msg()
        self.wpnts_msg.header.stamp = stamp
        self.global_wpnts_pub.publish(self.wpnts_msg)
        self.global_wpnts_scaled_pub.publish(self.wpnts_msg)
        self.local_wpnts_pub.publish(self.wpnts_msg)

    def _tick(self):
        # Advance ego and opponent along the track.
        self.ego_s = (self.ego_s + self.ego_speed * self.dt) % self.track_length
        self.opp_s = (self.opp_s + self.opp_speed * self.dt) % self.track_length

        # Ego odom in Frenet frame: position.x = s, position.y = d, twist.linear.x = vs
        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = 'map'
        odom.pose.pose.position.x = self.ego_s
        odom.pose.pose.position.y = 0.0
        odom.twist.twist.linear.x = self.ego_speed
        odom.twist.twist.linear.y = 0.0
        self.odom_pub.publish(odom)

        # Single dynamic opponent obstacle just ahead of ego.
        obs = Obstacle()
        obs.id = 0
        obs.s_start = self.opp_s - 0.2
        obs.s_end = self.opp_s + 0.2
        obs.s_center = self.opp_s
        obs.d_left = self.opp_d + 0.15
        obs.d_right = self.opp_d - 0.15
        obs.d_center = self.opp_d
        obs.vs = self.opp_speed
        obs.vd = 0.0
        obs.is_static = False
        obs.is_visible = True
        obs.is_actually_a_gap = False
        obs.s_var = 0.01
        obs.d_var = 0.01
        obs.vs_var = 0.01
        obs.vd_var = 0.01

        obs_arr = ObstacleArray()
        obs_arr.header.stamp = self.get_clock().now().to_msg()
        obs_arr.header.frame_id = 'map'
        obs_arr.obstacles = [obs]
        self.obstacles_pub.publish(obs_arr)

        # Keep the state machine in "OVERTAKE" and the OT-section gate open so
        # sqp_avoidance_node and the opponent trackers actually do work instead
        # of idling in their "waiting for inputs" branches.
        self.state_pub.publish(String(data='OVERTAKE'))
        self.ot_section_pub.publish(Bool(data=True))


def main(args=None):
    rclpy.init(args=args)
    node = DummyFullGraphPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
