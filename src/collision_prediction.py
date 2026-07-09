#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rcl_interfaces.msg import SetParametersResult, ParameterDescriptor, FloatingPointRange, IntegerRange

import numpy as np
from std_msgs.msg import Header, Bool, String
from nav_msgs.msg import Odometry
from f110_msgs.msg import ObstacleArray, WpntArray, Obstacle, OpponentTrajectory
from visualization_msgs.msg import Marker, MarkerArray

# Use the direct in-process class instead of the ROS service
from frenet_conversion.frenet_converter import FrenetConverter
import copy

class CollisionPredictor(Node):
    """
    Predict the region of collision between the ego car and the opponent.
    """

    def __init__(self):
        super().__init__('collision_predictor')

        self.qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.opponent_traj_topic = '/opponent_trajectory'

        self.opponent_state_sub = self.create_subscription(ObstacleArray, "/perception/obstacles", self.opponent_state_cb, self.qos)
        self.odom_sub = self.create_subscription(Odometry, "/car_state/odom_frenet", self.odom_cb, self.qos)
        self.opponent_trajectory_sub = self.create_subscription(OpponentTrajectory, self.opponent_traj_topic, self.opponent_trajectory_cb, self.qos)
        self.wpnts_updated_sub = self.create_subscription(WpntArray, '/global_waypoints_updated', self.wpnts_updated_cb, self.qos)
        self.state_sub = self.create_subscription(String, "/state_machine", self.state_cb, self.qos)

        self.loop_rate = 10 #Hz

        # Callback data
        self.opponent_pos = ObstacleArray()
        self.car_odom = Odometry()
        self.wpnts_opponent = list()
        self.wpnts_updated = list()
        self.state = ""
        self.max_s_opponent = 0.0
        self.max_s_updated = 0.0

        self.speed_offset = 0.0

        # NOTE: n_time_steps, save_distance_back, and max_a below were
        # 200/0.4/5.5 in the version this was ported from -- those are
        # dyn_collision_tuner.cfg's rospy.get_param() *fallback strings* in
        # the ROS1 dyn_param_cb, which had drifted from the .cfg's actual
        # declared defaults (400/0.6/7.0). In ROS1 that fallback only ever
        # fired if the dynamic_reconfigure server hadn't published yet, so
        # in practice the stack always ran on the .cfg's real values. Using
        # the .cfg here, same as every other node's parameter defaults.
        self.time_steps = 400
        self.dt = 0.02
        self.save_distance_front = 0.6
        self.save_distance_back = 0.6
        self.max_v = 10.0
        self.min_v = 0.0
        self.max_a = 7.0
        self.min_a = 5.0
        self.max_expire_counter = 10

        # ROS2 parameters, with range bounds matching dyn_collision_tuner.cfg
        # so `ros2 param set`/rqt enforce the same limits the old
        # dynamic_reconfigure GUI did (Step 4: full runtime tuning support).
        self.declare_parameter('n_time_steps', self.time_steps, ParameterDescriptor(
            integer_range=[IntegerRange(from_value=10, to_value=500, step=1)]))
        self.declare_parameter('dt', self.dt, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=0.01, to_value=0.1, step=0.0)]))
        self.declare_parameter('save_distance_front', self.save_distance_front, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=0.1, to_value=1.0, step=0.0)]))
        self.declare_parameter('save_distance_back', self.save_distance_back, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=0.1, to_value=1.0, step=0.0)]))
        self.declare_parameter('max_v', self.max_v, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=5.0, to_value=15.0, step=0.0)]))
        self.declare_parameter('min_v', self.min_v, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=0.0, to_value=5.0, step=0.0)]))
        self.declare_parameter('max_a', self.max_a, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=4.0, to_value=20.0, step=0.0)]))
        self.declare_parameter('min_a', self.min_a, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=1.0, to_value=7.0, step=0.0)]))
        self.declare_parameter('max_expire_counter', self.max_expire_counter, ParameterDescriptor(
            integer_range=[IntegerRange(from_value=0, to_value=20, step=1)]))
        self.declare_parameter('speed_offset', self.speed_offset, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=-1.0, to_value=1.0, step=0.0)]))
        self._load_parameters()
        self.add_on_set_parameters_callback(self._on_parameter_update)

        self.expire_counter = 0

        self.marker_beginn = self.marker_init(a = 0.5, r = 0.63, g = 0.13, b = 0.94, id = 0)
        self.marker_end = self.marker_init(a = 0.5, r = 0.63, g = 0.13, b = 0.94, id = 1)

        self.opponent_lap_count = None
        self.ready_logged = False
        
        # Frenet conversion object
        self.converter = None
  
        self.marker_pub_beginn = self.create_publisher(Marker, "/collision_predict/beginn", self.qos)
        self.marker_pub_end = self.create_publisher(Marker, "/collision_predict/end", self.qos)
        self.collision_obs_pub = self.create_publisher(ObstacleArray, "/collision_prediction/obstacles", self.qos)
        self.force_trailing_pub = self.create_publisher(Bool, "collision_prediction/force_trailing", self.qos)

        self.timer = self.create_timer(1.0 / self.loop_rate, self.prediction_step)

    def opponent_state_cb(self, data: ObstacleArray):
        self.opponent_pos.header = data.header
        is_dynamic = False
        if len(data.obstacles) > 0:
            for obs in data.obstacles:
                if obs.is_static == False:
                    self.opponent_pos.obstacles = [obs]
                    is_dynamic = True
                    break
        if is_dynamic == False:
            self.opponent_pos.obstacles = []

    def odom_cb(self, data: Odometry): self.car_odom = data

    def opponent_trajectory_cb(self, data: OpponentTrajectory):
        self.wpnts_opponent = data.oppwpnts
        if len(self.wpnts_opponent) > 0:
            self.max_s_opponent = self.wpnts_opponent[-1].s_m
        self.opponent_lap_count = data.lap_count

    def wpnts_updated_cb(self, data: WpntArray):
        self.wpnts_updated = data.wpnts[:-1]
        if len(self.wpnts_updated) > 0:
            self.max_s_updated = self.wpnts_updated[-1].s_m
        
        # Initialize the FrenetConverter object the first time we get waypoints
        if self.converter is None and len(data.wpnts) > 0:
            wpnts_x = np.array([wpnt.x_m for wpnt in data.wpnts])
            wpnts_y = np.array([wpnt.y_m for wpnt in data.wpnts])
            wpnts_psi = np.array([wpnt.psi_rad for wpnt in data.wpnts])
            self.converter = FrenetConverter(wpnts_x, wpnts_y, wpnts_psi)
            self.get_logger().info("[Coll. Pred.] Initialized FrenetConverter object")

    def state_cb(self, data: String):
        self.state = data.data

    def _load_parameters(self):
        self.time_steps = int(self.get_parameter('n_time_steps').value)
        self.dt = float(self.get_parameter('dt').value)
        self.save_distance_front = float(self.get_parameter('save_distance_front').value)
        self.save_distance_back = float(self.get_parameter('save_distance_back').value)
        self.max_v = float(self.get_parameter('max_v').value)
        self.min_v = float(self.get_parameter('min_v').value)
        self.max_a = float(self.get_parameter('max_a').value)
        self.min_a = float(self.get_parameter('min_a').value)
        self.max_expire_counter = int(self.get_parameter('max_expire_counter').value)
        self.speed_offset = float(self.get_parameter('speed_offset').value)

    def _on_parameter_update(self, _params):
        self._load_parameters()
        self.get_logger().info(
            f"[Coll. Pred.] Updated params: steps={self.time_steps}, dt={self.dt}, "
            f"front={self.save_distance_front}, back={self.save_distance_back}, "
            f"max_v={self.max_v}, min_v={self.min_v}, max_a={self.max_a}, "
            f"min_a={self.min_a}, expire={self.max_expire_counter}, speed_offset={self.speed_offset}"
        )
        return SetParametersResult(successful=True)

    def _now_header(self):
        return Header(stamp=self.get_clock().now().to_msg(), frame_id="map")

    def marker_init(self, a = 1.0, r = 1.0, g = 0.0, b = 0.0, id = 0):
        marker = Marker(header=self._now_header(), id=id, type=Marker.SPHERE)
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.4
        marker.scale.y = 0.4
        marker.scale.z = 0.4
        marker.color.a = float(a)
        marker.color.r = float(r)
        marker.color.g = float(g)
        marker.color.b = float(b)
        return marker

    def delete_all(self) -> None:
        empty_marker = Marker(header=self._now_header(), id=0)
        empty_marker.action = Marker.DELETE
        self.marker_pub_beginn.publish(empty_marker)
        empty_marker.id = 1
        self.marker_pub_end.publish(empty_marker)

        empty_obs_arr = ObstacleArray(header=self._now_header())
        self.collision_obs_pub.publish(empty_obs_arr)

    def prediction_step(self):
        if (
            len(self.wpnts_updated) == 0
            or len(self.wpnts_opponent) == 0
            or len(self.opponent_pos.obstacles) == 0
            or self.max_s_opponent <= 0.0
            or self.max_s_updated <= 0.0
            or self.opponent_lap_count is None
            or self.converter is None
        ):
            if not self.ready_logged:
                self.get_logger().info("[Coll. Pred.] Waiting for required inputs and FrenetConverter...")
                self.ready_logged = True
            self.expire_counter = min(self.expire_counter + 1, self.max_expire_counter)
            if self.expire_counter >= self.max_expire_counter:
                self.delete_all()
            return

        if self.ready_logged:
            self.get_logger().info("[Coll. Pred.] Collision Predictor ready!")
            self.ready_logged = False

        opponent_pos_copy = copy.deepcopy(self.opponent_pos)
        if len(opponent_pos_copy.obstacles) == 0:
            self.expire_counter = min(self.expire_counter + 1, self.max_expire_counter)
            if self.expire_counter >= self.max_expire_counter:
                self.delete_all()
            return

        s_points_global_array = np.array([wpnt.s_m for wpnt in self.wpnts_opponent])
        s_points_updated_array = np.array([wpnt.s_m for wpnt in self.wpnts_updated])

        ego_position = self.car_odom.pose.pose.position.x
        opponent_position = opponent_pos_copy.obstacles[0].s_center
        if ego_position > self.max_s_updated * (2/3) and opponent_position < self.max_s_updated * (1/3):
            opponent_position += self.max_s_updated

        current_opponent_d = opponent_pos_copy.obstacles[0].d_center
        opponent_approx_indx = np.abs(s_points_global_array - opponent_position).argmin()
        opponent_raceline_d = self.wpnts_opponent[opponent_approx_indx].d_m

        force_trailing = abs(current_opponent_d - opponent_raceline_d) > 0.25 or self.opponent_lap_count < 1
        self.force_trailing_pub.publish(Bool(data=force_trailing))

        current_ego_speed = self.car_odom.twist.twist.linear.x

        beginn = False
        end = False
        beginn_s = 0.0
        end_s = 0.0
        beginn_d = 0.0
        end_d = 0.0

        for _ in range(self.time_steps):
            opponent_approx_indx = np.abs(s_points_global_array - (opponent_position % self.max_s_opponent)).argmin()
            ego_approx_indx = np.abs(s_points_updated_array - (ego_position % self.max_s_updated)).argmin()

            opponent_speed = self.wpnts_opponent[opponent_approx_indx].proj_vs_mps
            ego_speed = self.wpnts_updated[ego_approx_indx].vx_mps

            acceleration = self.min_a + (self.max_a - self.min_a) / max([self.max_v - self.min_v, 10e-6]) * (self.max_v - current_ego_speed)

            if current_ego_speed < ego_speed:
                ego_position = ego_position + current_ego_speed * self.dt + 0.5 * acceleration * self.dt**2
                opponent_position = opponent_position + opponent_speed * self.dt
                current_ego_speed += acceleration * self.dt
            else:
                ego_position = ego_position + ego_speed * self.dt
                opponent_position = opponent_position + opponent_speed * self.dt

            opponent_d = self.wpnts_opponent[opponent_approx_indx].d_m

            if (
                beginn == False
                and (
                    ((opponent_position - ego_position) % self.max_s_updated) < self.save_distance_front
                    or abs(opponent_position - ego_position) < self.save_distance_front
                )
            ):
                beginn_s = ego_position
                beginn_d = opponent_d
                beginn = True
            elif beginn == True and end == False and (ego_position - opponent_position) > self.save_distance_back:
                end_s = ego_position
                end_d = opponent_d
                end = True
                break

        if beginn == True and end == False:
            end_s = opponent_position
            end_d = opponent_d

        if beginn == True:
            if end == True:
                if beginn_d < end_d:
                    d_right = beginn_d - 0.25
                    d_left = end_d + 0.25
                else:
                    d_right = end_d - 0.25
                    d_left = beginn_d + 0.25
            else:
                d_right = -10.0
                d_left = 10.0

            collision_obs = Obstacle(
                id=0,
                d_left=d_left,
                d_right=d_right,
                d_center=(d_right + d_left) / 2,
                vs=0.0,
                vd=0.0,
                is_actually_a_gap=False,
                is_static=False,
            )
            collision_obs.s_start = beginn_s
            collision_obs.s_end = end_s
            collision_obs.s_center = (beginn_s + end_s) / 2

            collision_obs_arr = ObstacleArray(header=self._now_header(), obstacles=[collision_obs])
            self.collision_obs_pub.publish(collision_obs_arr)
            self.expire_counter = 0

            # Convert to Cartesian using the in-process converter
            cartesian_beginn = self.converter.get_cartesian([beginn_s % self.max_s_updated], [beginn_d])
            cartesian_end = self.converter.get_cartesian([end_s % self.max_s_updated], [end_d])
            
            if cartesian_beginn is not None and cartesian_end is not None:
                self.marker_beginn.header = self._now_header()
                # get_cartesian returns [[x1, x2...], [y1, y2...]]
                self.marker_beginn.pose.position.x = float(cartesian_beginn[0][0])
                self.marker_beginn.pose.position.y = float(cartesian_beginn[1][0])
                self.marker_pub_beginn.publish(self.marker_beginn)

                self.marker_end.header = self._now_header()
                self.marker_end.pose.position.x = float(cartesian_end[0][0])
                self.marker_end.pose.position.y = float(cartesian_end[1][0])
                self.marker_pub_end.publish(self.marker_end)

        self.expire_counter += 1
        if self.expire_counter >= self.max_expire_counter:
            self.expire_counter = self.max_expire_counter
            self.delete_all()

def main(args=None):
    rclpy.init(args=args)
    node = CollisionPredictor()
    try:
        # Standard executor is fine now that we aren't doing synchronous service calls
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()