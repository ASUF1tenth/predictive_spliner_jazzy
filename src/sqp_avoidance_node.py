#!/usr/bin/env python3
import time
from copy import deepcopy

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rcl_interfaces.msg import SetParametersResult, ParameterDescriptor, FloatingPointRange, IntegerRange

from nav_msgs.msg import Odometry
from f110_msgs.msg import Wpnt, WpntArray, Obstacle, ObstacleArray, OTWpntArray, OpponentTrajectory
from visualization_msgs.msg import MarkerArray, Marker
from std_msgs.msg import Float32MultiArray, Float32, Bool
from scipy.optimize import minimize

# Core Frenet converter library dependency
from frenet_conversion.frenet_converter import FrenetConverter


class SQPAvoidance(Node):
    """
    Creates an overtaking trajectory around obstacles/opponents using SQP optimization.
    """

    def __init__(self):
        super().__init__('sqp_avoidance_node')

        # ---- State ----
        self.frenet_state = None
        self.local_wpnts = None
        self.past_avoidance_d = []

        self.scaled_wpnts = None
        self.scaled_wpnts_msg = None
        self.scaled_vmax = None
        self.scaled_max_idx = None
        self.scaled_max_s = None
        self.scaled_delta_s = None

        self.wpnts_updated = None
        self.max_s_updated = None
        self.max_idx_updated = None

        self.obs = ObstacleArray()
        self.obs_perception = ObstacleArray()
        self.obs_predict = ObstacleArray()

        self.opponent_waypoints = None
        self.max_opp_idx = None
        self.opponent_wpnts_sm = None

        self.last_ot_side = ""
        self.ot_section_check = False

        # Solver constraint bounds
        self.min_radius = 0.05  
        self.max_kappa = 1 / self.min_radius
        self.width_car = 0.28

        self.down_sampled_delta_s = None
        self.global_traj_kappas = None

        self.global_waypoints = None
        self.global_waypoints_psi = None
        self.converter = None

        # ---- ROS2 parameters ----
        self.declare_parameter('measure', False)
        self.measure = self.get_parameter('measure').value

        # Range bounds matching dyn_sqp_tuner.cfg so `ros2 param set`/rqt
        # enforce the same limits the old dynamic_reconfigure GUI did
        # (Step 4: full runtime tuning support).
        self.declare_parameter('evasion_dist', 0.35, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=0.0, to_value=1.25, step=0.0)]))
        self.declare_parameter('obs_traj_tresh', 1.5, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=0.1, to_value=2.0, step=0.0)]))
        self.declare_parameter('spline_bound_mindist', 0.20, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=0.05, to_value=1.0, step=0.0)]))
        self.declare_parameter('lookahead_dist', 15.0, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=1.0, to_value=50.0, step=0.0)]))
        self.declare_parameter('avoidance_resolution', 30, ParameterDescriptor(
            integer_range=[IntegerRange(from_value=10, to_value=100, step=1)]))
        self.declare_parameter('back_to_raceline_before', 6.0, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=0.5, to_value=10.0, step=0.0)]))
        self.declare_parameter('back_to_raceline_after', 8.0, ParameterDescriptor(
            floating_point_range=[FloatingPointRange(from_value=0.5, to_value=10.0, step=0.0)]))
        self.declare_parameter('avoid_static_obs', False)

        self.evasion_dist = self.get_parameter('evasion_dist').value
        self.obs_traj_tresh = self.get_parameter('obs_traj_tresh').value
        self.spline_bound_mindist = self.get_parameter('spline_bound_mindist').value
        self.lookahead = self.get_parameter('lookahead_dist').value
        self.avoidance_resolution = self.get_parameter('avoidance_resolution').value
        self.back_to_raceline_before = self.get_parameter('back_to_raceline_before').value
        self.back_to_raceline_after = self.get_parameter('back_to_raceline_after').value
        self.avoid_static_obs = self.get_parameter('avoid_static_obs').value

        self.add_on_set_parameters_callback(self.dyn_param_cb)

        # ---- Subscribers ----
        qos_profile = QoSProfile(depth=10)
        self.create_subscription(ObstacleArray, "/perception/obstacles", self.obs_perception_cb, qos_profile)
        self.create_subscription(ObstacleArray, "/collision_prediction/obstacles", self.obs_prediction_cb, qos_profile)
        self.create_subscription(Odometry, "/car_state/odom_frenet", self.state_cb, qos_profile)
        self.create_subscription(WpntArray, "/global_waypoints_scaled", self.scaled_wpnts_cb, qos_profile)
        self.create_subscription(WpntArray, "/local_waypoints", self.local_wpnts_cb, qos_profile)
        self.create_subscription(WpntArray, "/global_waypoints", self.gb_cb, qos_profile)
        self.create_subscription(WpntArray, "/global_waypoints_updated", self.updated_wpnts_cb, qos_profile)
        self.create_subscription(OpponentTrajectory, "/opponent_trajectory", self.opponent_trajectory_cb, qos_profile)
        self.create_subscription(Bool, "/ot_section_check", self.ot_sections_check_cb, qos_profile)

        # ---- Publishers ----
        self.mrks_pub = self.create_publisher(MarkerArray, "/planner/avoidance/markers_sqp", qos_profile)
        self.evasion_pub = self.create_publisher(OTWpntArray, "/planner/avoidance/otwpnts", qos_profile)
        self.merger_pub = self.create_publisher(Float32MultiArray, "/planner/avoidance/merger", qos_profile)
        
        if self.measure:
            self.measure_pub = self.create_publisher(Float32, "/planner/pspliner_sqp/latency", qos_profile)

        # ---- Async Readiness Verification Timer Loop ----
        self.get_logger().info("[OBS Spliner] Core node ready. Guarding loop callbacks for safe startup dependency alignment.")
        self.create_timer(1.0 / 20.0, self.loop)

    #################### DYNAMIC PARAMS ####################
    def dyn_param_cb(self, params):
        for param in params:
            if param.name == 'evasion_dist':
                self.evasion_dist = param.value
            elif param.name == 'obs_traj_tresh':
                self.obs_traj_tresh = param.value
            elif param.name == 'spline_bound_mindist':
                self.spline_bound_mindist = param.value
            elif param.name == 'lookahead_dist':
                self.lookahead = param.value
            elif param.name == 'avoidance_resolution':
                self.avoidance_resolution = param.value
            elif param.name == 'back_to_raceline_before':
                self.back_to_raceline_before = param.value
            elif param.name == 'back_to_raceline_after':
                self.back_to_raceline_after = param.value
            elif param.name == 'avoid_static_obs':
                self.avoid_static_obs = param.value

        self.get_logger().info(
            f"[Planner] Dynamic reconf triggered new spline params: \n"
            f" Evasion apex distance: {self.evasion_dist} [m],\n"
            f" Obstacle trajectory treshold: {self.obs_traj_tresh} [m]\n"
        )
        return SetParametersResult(successful=True)

    #################### CALLBACKS ####################
    def obs_perception_cb(self, msg: ObstacleArray):
        self.obs_perception = msg
        self.obs_perception.obstacles = [obs for obs in msg.obstacles if obs.is_static]
        if self.avoid_static_obs:
            self.obs.header = msg.header
            self.obs.obstacles = self.obs_perception.obstacles + self.obs_predict.obstacles

    def obs_prediction_cb(self, msg: ObstacleArray):
        self.obs_predict = msg
        self.obs = self.obs_predict
        if self.avoid_static_obs:
            self.obs.obstacles = self.obs.obstacles + self.obs_perception.obstacles

    def state_cb(self, msg: Odometry):
        self.frenet_state = msg

    def gb_cb(self, msg: WpntArray):
        self.global_waypoints = np.array([[wpnt.x_m, wpnt.y_m] for wpnt in msg.wpnts])
        self.global_waypoints_psi = np.array([wpnt.psi_rad for wpnt in msg.wpnts])

    def scaled_wpnts_cb(self, msg: WpntArray):
        self.scaled_wpnts = np.array([[wpnt.s_m, wpnt.d_m] for wpnt in msg.wpnts])
        self.scaled_wpnts_msg = msg
        v_max = np.max(np.array([wpnt.vx_mps for wpnt in msg.wpnts]))
        if self.scaled_vmax != v_max:
            self.scaled_vmax = v_max
            self.scaled_max_idx = msg.wpnts[-1].id
            self.scaled_max_s = msg.wpnts[-1].s_m
            self.scaled_delta_s = msg.wpnts[1].s_m - msg.wpnts[0].s_m

    def updated_wpnts_cb(self, msg: WpntArray):
        self.wpnts_updated = msg.wpnts[:-1]
        self.max_s_updated = self.wpnts_updated[-1].s_m
        self.max_idx_updated = self.wpnts_updated[-1].id

    def local_wpnts_cb(self, msg: WpntArray):
        self.local_wpnts = np.array([[wpnt.s_m, wpnt.d_m] for wpnt in msg.wpnts])

    def opponent_trajectory_cb(self, msg: OpponentTrajectory):
        self.opponent_waypoints = msg.oppwpnts
        self.max_opp_idx = len(msg.oppwpnts) - 1
        self.opponent_wpnts_sm = np.array([wpnt.s_m for wpnt in msg.oppwpnts])

    def ot_sections_check_cb(self, msg: Bool):
        self.ot_section_check = msg.data

    #################### MAIN LOOP ####################
    def loop(self):
        # Fixed: Non-blocking asynchronous gate to prevent constructor deadlocking
        if (self.scaled_wpnts_msg is None or self.frenet_state is None or 
                self.local_wpnts is None or self.global_waypoints is None):
            return

        # Initialize lazy configuration instance safe in callback timeline
        if self.converter is None:
            self.converter = FrenetConverter(self.global_waypoints[:, 0], self.global_waypoints[:, 1], self.global_waypoints_psi)
            self.get_logger().info("[Spliner] initialized FrenetConverter object successfully.")

        start_time = time.perf_counter()
        obs = deepcopy(self.obs)
        mrks = MarkerArray()
        frenet_state = self.frenet_state
        self.current_d = frenet_state.pose.pose.position.y
        self.cur_s = frenet_state.pose.pose.position.x

        # Obstacle pre-processing
        obs.obstacles = sorted(obs.obstacles, key=lambda o: o.s_start)
        considered_obs = []
        for o in obs.obstacles:
            if abs(o.d_center) < self.obs_traj_tresh and (o.s_start - self.cur_s) % self.scaled_max_s < self.lookahead:
                considered_obs.append(o)

        # If there is an obstacle and we are in an OT section
        if len(considered_obs) > 0 and self.ot_section_check:
            evasion_x, evasion_y, evasion_s, evasion_d, evasion_v = self.sqp_solver(
                considered_obs, frenet_state.pose.pose.position.x)
            if len(evasion_s) > 0:
                self.merger_pub.publish(Float32MultiArray(
                    data=[considered_obs[-1].s_end % self.scaled_max_s, evasion_s[-1] % self.scaled_max_s]))
        else:
            # Nothing to overtake anymore -> clean tracking frames
            del_mrk = Marker()
            del_mrk.header.stamp = self.get_clock().now().to_msg()
            del_mrk.action = Marker.DELETEALL
            mrks.markers = [del_mrk]
            self.mrks_pub.publish(mrks)

        if self.measure and hasattr(self, 'measure_pub'):
            self.measure_pub.publish(Float32(data=time.perf_counter() - start_time))

    def sqp_solver(self, considered_obs: list, cur_s: float):
        danger_flag = False
        initial_guess_object = self.group_objects(considered_obs)
        
        # Fixed: Slice explicitly targeting longitudinal 's' column to fix 2D calculation bug
        initial_guess_object_start_idx = np.abs(self.scaled_wpnts[:, 0] - initial_guess_object.s_start).argmin()
        initial_guess_object_end_idx = np.abs(self.scaled_wpnts[:, 0] - initial_guess_object.s_end).argmin()
        
        gb_idxs = np.array(range(
            initial_guess_object_start_idx,
            initial_guess_object_start_idx + (initial_guess_object_end_idx - initial_guess_object_start_idx) % self.scaled_max_idx
        )) % self.scaled_max_idx
        if len(gb_idxs) < 20:
            gb_idxs = [int(initial_guess_object.s_center / self.scaled_delta_s + i) % self.scaled_max_idx for i in range(20)]

        side, initial_apex = self._more_space(initial_guess_object, self.scaled_wpnts_msg.wpnts, gb_idxs)
        kappas = np.array([self.scaled_wpnts_msg.wpnts[gb_idx].kappa_radpm for gb_idx in gb_idxs])
        max_kappa = np.max(np.abs(kappas))
        outside = "left" if np.sum(kappas) < 0 else "right"

        if side == outside:
            for i in range(len(considered_obs)):
                considered_obs[i].s_end = considered_obs[i].s_end + (
                    considered_obs[i].s_end - considered_obs[i].s_start) % self.max_s_updated * max_kappa * (
                    self.width_car + self.evasion_dist)

        min_s_obs_start = self.scaled_max_s
        max_s_obs_end = 0
        for o in considered_obs:
            if o.s_start < min_s_obs_start:
                min_s_obs_start = o.s_start
            if o.s_end > max_s_obs_end:
                max_s_obs_end = o.s_end
            if o.d_left > 3 or o.d_right < -3:
                danger_flag = True

        start_avoidance = max((min_s_obs_start - self.back_to_raceline_before), cur_s)
        end_avoidance = max_s_obs_end + self.back_to_raceline_after

        s_avoidance = np.linspace(start_avoidance, end_avoidance, self.avoidance_resolution)
        self.down_sampled_delta_s = s_avoidance[1] - s_avoidance[0]
        scaled_wpnts_indices = np.array(
            [np.abs(self.scaled_wpnts[:, 0] - s % self.scaled_max_s).argmin() for s in s_avoidance])
        corresponding_scaled_wpnts = [self.scaled_wpnts_msg.wpnts[i] for i in scaled_wpnts_indices]
        bounds = np.array([
            (-wpnt.d_right + self.spline_bound_mindist, wpnt.d_left - self.spline_bound_mindist)
            for wpnt in corresponding_scaled_wpnts
        ])

        # Curvature math handling
        x_global_points = np.array([wpnt.x_m for wpnt in corresponding_scaled_wpnts])
        y_global_points = np.array([wpnt.y_m for wpnt in corresponding_scaled_wpnts])
        x_prime = np.diff(x_global_points)
        x_prime = np.where(x_prime == 0, 1e-6, x_prime)
        y_prime = np.diff(y_global_points)
        y_prime = np.where(y_prime == 0, 1e-6, y_prime)
        x_prime_prime = np.diff(x_prime)
        y_prime_prime = np.diff(y_prime)
        x_prime = x_prime[:-1]
        y_prime = y_prime[:-1]
        self.global_traj_kappas = (x_prime * y_prime_prime - y_prime * x_prime_prime) / (
            (x_prime ** 2 + y_prime ** 2) ** (3 / 2))

        self.obs_downsampled_indices = np.array([])
        self.obs_downsampled_center_d = np.array([])
        self.obs_downsampled_min_dist = np.array([])

        for o in considered_obs:
            obs_idx_start = np.abs(s_avoidance - o.s_start).argmin()
            obs_idx_end = np.abs(s_avoidance - o.s_end).argmin()

            if obs_idx_start < len(s_avoidance) - 2:
                if o.is_static or obs_idx_end == obs_idx_start:
                    if obs_idx_end == obs_idx_start:
                        obs_idx_end = obs_idx_start + 1
                    self.obs_downsampled_indices = np.append(
                        self.obs_downsampled_indices, np.arange(obs_idx_start, obs_idx_end + 1))
                    self.obs_downsampled_center_d = np.append(
                        self.obs_downsampled_center_d,
                        np.full(obs_idx_end - obs_idx_start + 1, (o.d_left + o.d_right) / 2))
                    self.obs_downsampled_min_dist = np.append(
                        self.obs_downsampled_min_dist,
                        np.full(obs_idx_end - obs_idx_start + 1, (o.d_left - o.d_right) / 2 + self.width_car + self.evasion_dist))
                else:
                    indices = np.arange(obs_idx_start, obs_idx_end + 1)
                    self.obs_downsampled_indices = np.append(self.obs_downsampled_indices, indices)
                    opp_wpnts_idx = [
                        np.abs(self.opponent_wpnts_sm - s_avoidance[int(idx)] % self.max_opp_idx).argmin()
                        for idx in indices
                    ]
                    d_opp_downsampled_array = np.array(
                        [self.opponent_waypoints[opp_idx].d_m for opp_idx in opp_wpnts_idx])
                    self.obs_downsampled_center_d = np.append(self.obs_downsampled_center_d, d_opp_downsampled_array)
                    self.obs_downsampled_min_dist = np.append(
                        self.obs_downsampled_min_dist,
                        np.full(obs_idx_end - obs_idx_start + 1, self.width_car + self.evasion_dist))

        self.obs_downsampled_indices = self.obs_downsampled_indices.astype(int)

        clipped_speed = np.clip(self.frenet_state.twist.twist.linear.x, 1, 6.5)
        radius_speed = min([clipped_speed, self.wpnts_updated[(scaled_wpnts_indices[0]) % self.max_idx_updated].vx_mps])
        self.min_radius = np.interp(radius_speed, [1, 6, 7], [0.2, 2, 4])
        self.max_kappa = 1 / self.min_radius

        if len(self.past_avoidance_d) == 0:
            initial_guess = np.full(len(s_avoidance), initial_apex)
        else:
            initial_guess = self.past_avoidance_d

        result = self.solve_sqp(initial_guess, bounds)

        if result.success:
            n_global_avoidance_points = int((end_avoidance - start_avoidance) / self.scaled_delta_s)
            s_array = np.linspace(start_avoidance, end_avoidance, n_global_avoidance_points)
            evasion_d = np.interp(s_array, s_avoidance, result.x)
            evasion_s = np.mod(s_array, self.scaled_max_s)
            resp = self.converter.get_cartesian(evasion_s, evasion_d)
            evasion_x = resp[0, :]
            evasion_y = resp[1, :]
            downsampled_v = np.array([wpnt.vx_mps for wpnt in corresponding_scaled_wpnts])
            evasion_v = np.interp(s_array, s_avoidance, downsampled_v)

            evasion_wpnts_msg = OTWpntArray()
            evasion_wpnts_msg.header.stamp = self.get_clock().now().to_msg()
            evasion_wpnts_msg.header.frame_id = "map"
            evasion_wpnts_msg.wpnts = [
                Wpnt(id=i, s_m=s, d_m=d, x_m=x, y_m=y, vx_mps=v)
                for i, (x, y, s, d, v) in enumerate(zip(evasion_x, evasion_y, evasion_s, evasion_d, evasion_v))
            ]
            self.past_avoidance_d = result.x
            mean_d = np.mean(evasion_d)
            self.last_ot_side = "left" if mean_d > 0 else "right"
        else:
            evasion_x, evasion_y, evasion_s, evasion_d, evasion_v = [], [], [], [], []
            evasion_wpnts_msg = OTWpntArray()
            evasion_wpnts_msg.header.stamp = self.get_clock().now().to_msg()
            evasion_wpnts_msg.header.frame_id = "map"
            evasion_wpnts_msg.wpnts = []
            self.past_avoidance_d = []

        self.evasion_pub.publish(evasion_wpnts_msg)
        self.visualize_sqp(evasion_s, evasion_d, evasion_x, evasion_y, evasion_v)

        return evasion_x, evasion_y, evasion_s, evasion_d, evasion_v

    #################### OPTIMAL TRAJECTORY SOLVER ####################
    def objective_function(self, d):
        return np.sum((d) ** 2) * 10 + np.sum(np.diff(np.diff(d)) ** 2) * 100 + (np.diff(d)[0] ** 2) * 1000

    def start_on_raceline_constraint(self, d):
        return np.array([0.02 - abs(d[0] - self.current_d), 0.02 - abs(d[-2]), 0.02 - abs(d[-1])])

    def obstacle_constraint(self, d):
        distance_to_obstacle = np.abs(d[self.obs_downsampled_indices] - self.obs_downsampled_center_d)
        return distance_to_obstacle - self.obs_downsampled_min_dist

    def consecutive_points_constraint(self, d):
        points = d[self.obs_downsampled_indices]
        violations = []
        for i in range(len(points) - 1):
            if not ((points[i] > self.obs_downsampled_center_d[i] and points[i + 1] > self.obs_downsampled_center_d[i + 1])
                    or (points[i] < self.obs_downsampled_center_d[i] and points[i + 1] < self.obs_downsampled_center_d[i + 1])):
                violations.append(-1)
            else:
                violations.append(1)
        return violations

    def turning_radius_constraint(self, d):
        y_prime = np.diff(d)
        y_prime = np.where(y_prime == 0, 1e-6, y_prime)
        y_prime_prime = np.diff(y_prime)
        y_prime = y_prime[:-1]
        kappa = (self.down_sampled_delta_s * y_prime_prime) / ((self.down_sampled_delta_s ** 2) ** (3 / 2))
        total_kappa = self.global_traj_kappas - kappa
        return self.max_kappa - abs(total_kappa)

    def first_point_constraint(self, d):
        return np.array([self.down_sampled_delta_s - abs(d[1] - d[0])])

    def combined_equality_constraints(self, d):
        return self.start_on_raceline_constraint(d)

    def combined_inequality_constraints(self, d):
        return np.concatenate([
            self.obstacle_constraint(d),
            self.consecutive_points_constraint(d),
            self.turning_radius_constraint(d),
            self.first_point_constraint(d),
        ])

    def solve_sqp(self, d_array, track_boundaries):
        return minimize(
            self.objective_function, d_array, method='SLSQP', jac='10-point',
            bounds=track_boundaries,
            constraints=[
                {'type': 'eq', 'fun': self.combined_equality_constraints},
                {'type': 'ineq', 'fun': self.combined_inequality_constraints},
            ],
            options={'ftol': 1e-1, 'maxiter': 20, 'disp': False},
        )

    def group_objects(self, obstacles: list):
        initial_guess_object = obstacles[0]
        for o in obstacles:
            if o.d_left > initial_guess_object.d_left:
                initial_guess_object.d_left = o.d_left
            if o.d_right < initial_guess_object.d_right:
                initial_guess_object.d_right = o.d_right
            if o.s_start < initial_guess_object.s_start:
                initial_guess_object.s_start = o.s_start
            if o.s_end > initial_guess_object.s_end:
                initial_guess_object.s_end = o.s_end
        initial_guess_object.s_center = (initial_guess_object.s_start + initial_guess_object.s_end) / 2
        return initial_guess_object

    def _more_space(self, obstacle: Obstacle, gb_wpnts, gb_idxs):
        left_boundary_mean = np.mean([gb_wpnts[gb_idx].d_left for gb_idx in gb_idxs])
        right_boundary_mean = np.mean([gb_wpnts[gb_idx].d_right for gb_idx in gb_idxs])
        left_gap = abs(left_boundary_mean - obstacle.d_left)
        right_gap = abs(right_boundary_mean + obstacle.d_right)
        min_space = self.evasion_dist + self.spline_bound_mindist

        if right_gap > min_space and left_gap < min_space:
            d_apex_right = obstacle.d_right - self.evasion_dist
            if d_apex_right > 0:
                d_apex_right = 0
            return "right", d_apex_right
        elif left_gap > min_space and right_gap < min_space:
            d_apex_left = obstacle.d_left + self.evasion_dist
            if d_apex_left < 0:
                d_apex_left = 0
            return "left", d_apex_left
        else:
            candidate_d_apex_left = obstacle.d_left + self.evasion_dist
            candidate_d_apex_right = obstacle.d_right - self.evasion_dist
            if abs(candidate_d_apex_left) <= abs(candidate_d_apex_right):
                if candidate_d_apex_left < 0:
                    candidate_d_apex_left = 0
                return "left", candidate_d_apex_left
            else:
                if candidate_d_apex_right > 0:
                    candidate_d_apex_right = 0
                return "right", candidate_d_apex_right

    #################### VISUALIZATION ####################
    def visualize_sqp(self, evasion_s, evasion_d, evasion_x, evasion_y, evasion_v):
        mrks = MarkerArray()
        if len(evasion_s) == 0:
            return
            
        # Fixed: Safeguard against potential division by zero if uninitialized map tracks hit
        denominator = self.scaled_vmax if (self.scaled_vmax is not None and self.scaled_vmax > 0.0) else 1.0
        
        for i in range(len(evasion_s)):
            mrk = Marker()
            mrk.header.stamp = self.get_clock().now().to_msg()
            mrk.header.frame_id = "map"
            mrk.type = Marker.CYLINDER
            mrk.scale.x = 0.1
            mrk.scale.y = 0.1
            mrk.scale.z = float(evasion_v[i] / denominator)
            mrk.color.a = 1.0
            mrk.color.g = 0.13
            mrk.color.r = 0.63
            mrk.color.b = 0.94
            mrk.id = i
            mrk.pose.position.x = float(evasion_x[i])
            mrk.pose.position.y = float(evasion_y[i])
            mrk.pose.position.z = float(evasion_v[i] / denominator / 2.0)
            mrk.pose.orientation.w = 1.0
            mrks.markers.append(mrk)
        self.mrks_pub.publish(mrks)


def main(args=None):
    rclpy.init(args=args)
    node = SQPAvoidance()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()