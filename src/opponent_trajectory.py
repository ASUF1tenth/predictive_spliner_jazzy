#!/usr/bin/env python3
"""
Opponent trajectory tracker -- ROS2 Jazzy port.

Step 3 scope only: rospy -> rclpy "shell" conversion (node boilerplate,
pub/sub, timers, logging, parameters). The GP regression / B-spline /
Frenet-frame math itself (project_opponent_trajectory, get_index,
find_nearest_dyn_obstacle, etc.) is untouched from the ROS1 original.

See the header comments on each divergence below for anything that doesn't
map 1:1 from ROS1 -> ROS2.
"""

import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from f110_msgs.msg import ObstacleArray, OpponentTrajectory, Obstacle, OppWpnt, WpntArray
# ProjOppTraj/ProjOppPoint aren't present in f110_msgs on ros2-jazzy -- they
# were ported into predictive_spliner/msg instead (see Step 2 notes /
# package.xml comments). This is one of the four affected nodes.
from predictive_spliner.msg import ProjOppTraj, ProjOppPoint
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String

# frenet_converter (ROS1 package) -> frenet_conversion (ROS2 package), same
# FrenetConverter class. This node already used the direct-class pattern in
# ROS1 (not the old frenet_conversion.srv/ServiceProxy pattern), so only the
# import path changes here -- no service-to-method-call rewrite needed.
from frenet_conversion.frenet_converter import FrenetConverter


class OpponentTrajectoryNode(Node):
    """
    Tracks the nearest dynamic opponent via LiDAR-derived obstacle detections,
    projects its raw (s, d) history onto the track each lap, and publishes it
    as a ProjOppTraj for the GP predictor node to consume.
    """

    def __init__(self):
        # NOTE: ROS1 used rospy.init_node('opponent_trajectory', anonymous=True).
        # ROS2 has no direct equivalent of anonymous=True (auto-suffixed node
        # names to allow multiple co-existing instances) -- node names must be
        # unique per running instance. If you need multiple instances of this
        # node, handle it via launch-file namespacing/remapping instead.
        super().__init__('opponent_trajectory')

        self.qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        # Separate callback groups for subscriptions vs. the main-loop timer.
        # WHY THIS MATTERS: the "off-trajectory recovery" wait further down
        # (ported unchanged from ROS1) does a bounded, blocking
        # `while ...: time.sleep(0.02)` inside one loop iteration, expecting
        # self.obstacle_array / self.opp_traj_count to keep updating via their
        # subscription callbacks *while it blocks*. ROS1's rospy runs
        # subscriber callbacks on their own thread by default, so that blocking
        # wait never stalled them. ROS2's default single-threaded executor
        # would stall them (nothing else runs while the timer callback blocks).
        # To preserve the original behavior we run this node with a
        # MultiThreadedExecutor (see main() below) and keep subscriptions and
        # the timer in separate callback groups so they can execute
        # concurrently. Flagging this as a real threading-model difference,
        # not a cosmetic one.
        self.sub_cb_group = MutuallyExclusiveCallbackGroup()
        self.timer_cb_group = MutuallyExclusiveCallbackGroup()

        # --- Persistent node state (unchanged from ROS1) ---
        # NOTE: self.opponent, self.opponent_trajectory_list,
        # self.opponent_as_obstacle, self.opponent_trajectory_list_of_obstacles,
        # self.oppwpnts, self.oppwpnts_list, and self.opponent_positions are
        # all initialized-but-never-read in the ROS1 original too -- preserved
        # here unchanged rather than pruned, since Step 3 is shell-only.
        self.opponent = [0, 0, 0, 0, False, True, 0]  # s, d, vs, vd, is_static, is_visible, timestamp
        self.position_in_map_frenet = []  # current position in frenet coordinates
        self.opponent_trajectory_list = []  # add all the points where the opponent was to this list
        self.opponent_as_obstacle = Obstacle()
        self.opponent_trajectory_list_of_obstacles = []
        self.oppwpnts = OppWpnt()
        self.oppwpnts_list = []
        self.converter = None
        self.opponent_positions = []
        self.track_length = 70  # initialize track_length with a feasible value
        self.opp_traj_count = 0
        self.overtake = False

        # Defaults so callbacks/helpers have something valid to read even
        # before the first message arrives on a given topic (ROS1 relied on
        # rospy.wait_for_message() to guarantee these existed before use --
        # see the readiness-flag pattern below for the ROS2 replacement).
        self.obstacle_array = ObstacleArray()
        self.opponent_trajectory = OpponentTrajectory()

        # NOTE: ROS1 also had `self.ros_time = rospy.Time()` here, but it was
        # never read anywhere else in the file -- dropped rather than ported,
        # since there's no clean parameterless ROS2 equivalent for genuinely
        # dead state.

        # --- Global-waypoints / FrenetConverter readiness ---
        # Replaces ROS1's two blocking `rospy.wait_for_message("/global_waypoints", ...)`
        # calls (one in __init__, one in make_opponent_trajectory()). The
        # converter and the main loop's one-time setup now both run the first
        # time global waypoints actually arrive, gated by these flags, instead
        # of blocking node construction / the main loop.
        self.waypoints = None
        self.glb_wpnts = None
        self._wpnts_ready = False
        self._obstacles_ready = False
        self._main_loop_ready = False

        # --- Parameters ---
        # Step 3 = static params only (declare + read once). Runtime-tunable
        # add_on_set_parameters_callback() support is Step 4, not here.
        self.declare_parameter('loop_rate', 25)
        self.loop_rate = int(self.get_parameter('loop_rate').value)

        # --- Publishers ---
        self.proj_opponent_trajectory_pub = self.create_publisher(ProjOppTraj, '/proj_opponent_trajectory', self.qos)
        self.marker_pub = self.create_publisher(MarkerArray, '/opponent_marker', self.qos)

        # --- Subscribers ---
        self.create_subscription(ObstacleArray, "/perception/obstacles", self.obstacle_cb, self.qos, callback_group=self.sub_cb_group)
        self.create_subscription(Odometry, '/car_state/odom_frenet', self.car_state_frenet_cb, self.qos, callback_group=self.sub_cb_group)  # car frenet coordinates
        self.create_subscription(WpntArray, '/global_waypoints', self.glb_wpnts_cb, self.qos, callback_group=self.sub_cb_group)  # global waypoints
        self.create_subscription(OpponentTrajectory, '/opponent_trajectory', self.opp_traj_cb, self.qos, callback_group=self.sub_cb_group)
        self.create_subscription(String, '/state_machine', self.state_machine_cb, self.qos, callback_group=self.sub_cb_group)

        self.get_logger().info('[Opp Traj] Waiting for global waypoints and obstacles...')

        # Main loop, timer-driven. Replaces ROS1's
        # `while not rospy.is_shutdown(): ... rate.sleep()` loop in
        # make_opponent_trajectory() -- one timer tick == one loop iteration.
        self.timer = self.create_timer(1.0 / self.loop_rate, self._main_loop_tick, callback_group=self.timer_cb_group)

    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #
    def state_machine_cb(self, data: String):
        if data.data == "OVERTAKE":
            self.overtake = True
        else:
            self.overtake = False

    def obstacle_cb(self, data: ObstacleArray):
        self.obstacle_array = data
        self._obstacles_ready = True

    def car_state_frenet_cb(self, data: Odometry):
        s = data.pose.pose.position.x
        d = data.pose.pose.position.y
        vs = data.twist.twist.linear.x
        vd = data.twist.twist.linear.y
        self.position_in_map_frenet = np.array([s, d, vs, vd])

    def glb_wpnts_cb(self, data):
        self.waypoints = np.array([[wpnt.x_m, wpnt.y_m] for wpnt in data.wpnts])
        self.glb_wpnts = data
        self.track_length = data.wpnts[-1].s_m
        if not self._wpnts_ready:
            self._wpnts_ready = True
            self.converter = self._initialize_converter()

    def opp_traj_cb(self, data: OpponentTrajectory):
        if not self.overtake:
            self.opponent_trajectory = data
        self.opp_traj_count += 1

    def _initialize_converter(self) -> FrenetConverter:
        """Initialize the FrenetConverter object (runs once, from glb_wpnts_cb)."""
        waypoints_psi = np.array([wpnt.psi_rad for wpnt in self.glb_wpnts.wpnts])
        converter = FrenetConverter(self.waypoints[:, 0], self.waypoints[:, 1], waypoints_psi)
        self.get_logger().info("[Tracking] initialized FrenetConverter object")
        return converter

    # ------------------------------------------------------------------ #
    # Small ROS2 time helpers
    # ------------------------------------------------------------------ #
    def _now_sec(self) -> float:
        """Replaces rospy.Time.now().to_sec()."""
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def _stamp_to_sec(stamp) -> float:
        """
        Replaces ROS1's rospy.Time.to_sec(). In ROS2, header.stamp is a plain
        builtin_interfaces/Time message (sec/nanosec ints), not a convenience
        object with a .to_sec() method, so this has to be done manually.
        """
        return stamp.sec + stamp.nanosec * 1e-9

    # ------------------------------------------------------------------ #
    # Main loop (timer-driven)
    # ------------------------------------------------------------------ #
    def _setup_main_loop_state(self):
        """
        One-time setup, equivalent to the pre-loop block at the top of ROS1's
        make_opponent_trajectory() (everything before
        `while not rospy.is_shutdown():`). Runs on the first timer tick once
        global waypoints + obstacles have both arrived at least once.
        """
        self.lap_count = 0
        self.first_point = True
        # ROS1 re-fetched a fresh /global_waypoints message here via
        # wait_for_message(); using the latest one already cached by
        # glb_wpnts_cb is equivalent (and avoids a second blocking wait).
        self.global_wpnts = self.glb_wpnts
        self.ego_s_sorted = [wnpt.s_m for wnpt in self.global_wpnts.wpnts]
        self.bound_right = [wnpt.d_right for wnpt in self.global_wpnts.wpnts]  # all positive
        self.bound_left = [wnpt.d_left for wnpt in self.global_wpnts.wpnts]  # all positive
        self.treshold = self.track_length / 2  # treshold for checking if we are going "backwards" in the s direction
        self.number_of_wpnts = len(self.ego_s_sorted)
        self.raw_opponent_traj = np.zeros((self.number_of_wpnts, 11))
        self.projected_opponent_traj = ProjOppTraj()
        self.traversed_distance = 0
        self.index = None
        self.points_in_lap = 0
        # ROS1 froze track_length into a local variable at loop start rather
        # than reading self.track_length live on every iteration -- preserved
        # here for behavioral parity, even though self.track_length keeps
        # updating live via glb_wpnts_cb.
        self.loop_track_length = self.track_length
        self.marker_count = 0
        self.marker_max = 5
        self.mrk_array_msg = MarkerArray()
        self.initial_lap = True
        self.consecutive_points_off_opptraj = 0
        self.trav_dist = 0
        self._main_loop_ready = True

    def _main_loop_tick(self):
        """One iteration of ROS1's `while not rospy.is_shutdown(): ... rate.sleep()` loop."""
        # Replaces the two ROS1 wait_for_message() calls that gated entry
        # into the main loop (global waypoints, then obstacles).
        if not (self._wpnts_ready and self._obstacles_ready):
            return
        if not self._main_loop_ready:
            self._setup_main_loop_state()

        # Local aliases: constant for the lifetime of the loop (frozen in
        # _setup_main_loop_state(), matching ROS1's one-time capture before
        # `while not rospy.is_shutdown():`).
        ego_s_sorted = self.ego_s_sorted
        bound_left = self.bound_left
        bound_right = self.bound_right
        track_length = self.loop_track_length
        number_of_wpnts = self.number_of_wpnts
        marker_max = self.marker_max

        # Fresh-each-tick locals (ROS1: sampled at the top of each while-loop
        # iteration).
        skip = False  # unused in the ROS1 original too; kept for fidelity
        obstacle_array = self.obstacle_array
        position_in_map_frenet = self.position_in_map_frenet.copy() if hasattr(self.position_in_map_frenet, 'copy') else self.position_in_map_frenet

        if self.index is not None and self.lap_count >= 1:
            time_diff = self._now_sec() - self.raw_opponent_traj[self.index][6]
            if time_diff > 0.5:  # if the timestamp is older than 0.5 seconds we discard the measurement (variable)
                if self.points_in_lap > 5:  # publish some extra information about the opponent trajectory (variable)
                    self.projected_opponent_traj.nrofpoints = self.points_in_lap
                    self.lap_count += self.trav_dist / track_length
                    self.projected_opponent_traj.lapcount = self.lap_count
                    self.projected_opponent_traj.opp_is_on_trajectory = True
                    self.proj_opponent_trajectory_pub.publish(self.projected_opponent_traj)
                    self.projected_opponent_traj = ProjOppTraj()
                    self.raw_opponent_traj = np.zeros((number_of_wpnts, 11))

                    self.traversed_distance = 0
                    self.points_in_lap = 1
                    self.first_point = True
                    self.index = None
                else:
                    self.projected_opponent_traj = ProjOppTraj()
                    self.raw_opponent_traj = np.zeros((number_of_wpnts, 11))

                    self.traversed_distance = 0
                    self.points_in_lap = 1
                    self.first_point = True
                    self.index = None

        opponent = self.find_nearest_dyn_obstacle(obstacle_array=obstacle_array, position_in_map_frenet=position_in_map_frenet, track_length=track_length)
        if opponent is not None:
            old_index = self.index
            self.index = self.get_index(ego_s_sorted, opponent[0])

            if self.index != old_index:  # if the index is the same as the old index we dont update the opponent trajectory (this also gets rid of the delta time = 0 problem in simulation)
                self.raw_opponent_traj[self.index] = opponent  # s, d, vs, vd, is_static, is_visible, timestamp, s_var, d_var, vs_var, vd_var

                self.trav_dist, proj_opponent, ignore_datapoint_flag, self.first_point, publish_flag = self.project_opponent_trajectory(
                    old_index=old_index, index=self.index,
                    raw_opponent_traj=self.raw_opponent_traj,
                    proj_opponent_traj=self.projected_opponent_traj,
                    track_length=track_length,
                    trav_dist=self.traversed_distance,
                    bound_left=bound_left, bound_right=bound_right,
                    first_point=self.first_point)

                if ignore_datapoint_flag:
                    self.index = old_index

                else:
                    if self.lap_count >= 1 and self.opp_traj_count > 1:
                        self.consecutive_points_off_opptraj = self.check_if_opponent_is_on_predicted_trajectory(
                            proj_opponent=proj_opponent,
                            consecutive_points_off_opptraj=self.consecutive_points_off_opptraj,
                            opponent_trajectory=self.opponent_trajectory)
                    self.projected_opponent_traj.detections.append(proj_opponent)
                    if self.first_point:
                        self.projected_opponent_traj.detections.pop(0)
                    self.traversed_distance += self.trav_dist
                    self.first_point = False
                    self.points_in_lap += 1

                    mrk_msg = self._opp_to_marker(proj_opp=proj_opponent, id=self.marker_count, delete_bool=False)
                    if len(self.mrk_array_msg.markers) > marker_max:
                        del_mrk = self.mrk_array_msg.markers[0]
                        self.mrk_array_msg.markers.pop(0)
                        self.mrk_array_msg.markers.pop(0)

                        del_mrk.action = Marker.DELETEALL
                        self.mrk_array_msg.markers.append(del_mrk)
                        self.mrk_array_msg.markers.append(mrk_msg)
                    else:
                        self.mrk_array_msg.markers.append(mrk_msg)
                    self.marker_pub.publish(self.mrk_array_msg)
                    self.marker_count += 1
                if self.consecutive_points_off_opptraj > 5 and self.traversed_distance < track_length / 2:  # if the opponent is off the predicted trajectory for more than 5 points we discard the measurement (variable)
                    self.projected_opponent_traj.nrofpoints = self.points_in_lap
                    self.projected_opponent_traj.lapcount = self.lap_count
                    self.projected_opponent_traj.opp_is_on_trajectory = False
                    opp_traj_count_old = self.opp_traj_count
                    self.proj_opponent_trajectory_pub.publish(self.projected_opponent_traj)
                    start_time = self._now_sec()
                    # Bounded synchronous wait for a fresh /opponent_trajectory
                    # update -- see the callback-group / MultiThreadedExecutor
                    # note in __init__ for why this needs a multi-threaded
                    # executor in ROS2 to behave like it did under rospy.
                    while rclpy.ok() and self.opp_traj_count == opp_traj_count_old and self._now_sec() - start_time < 3:
                        # Wait for 0.02 seconds to get new opponent trajectory
                        time.sleep(0.02)
                        obstacle_array = self.obstacle_array
                        position_in_map_frenet = self.position_in_map_frenet.copy() if hasattr(self.position_in_map_frenet, 'copy') else self.position_in_map_frenet
                        opponent = self.find_nearest_dyn_obstacle(obstacle_array=obstacle_array, position_in_map_frenet=position_in_map_frenet, track_length=track_length)
                        if opponent is not None:
                            old_index = self.index
                            self.index = self.get_index(ego_s_sorted, opponent[0])

                            if self.index != old_index:
                                self.raw_opponent_traj[self.index] = opponent
                                self.trav_dist, proj_opponent, ignore_datapoint_flag, self.first_point, publish_flag = self.project_opponent_trajectory(
                                    old_index=old_index, index=self.index,
                                    raw_opponent_traj=self.raw_opponent_traj,
                                    proj_opponent_traj=self.projected_opponent_traj,
                                    track_length=track_length,
                                    trav_dist=self.traversed_distance,
                                    bound_left=bound_left, bound_right=bound_right,
                                    first_point=self.first_point)
                                if ignore_datapoint_flag:
                                    self.index = old_index
                                else:
                                    self.projected_opponent_traj.detections.append(proj_opponent)
                                    if self.first_point:
                                        self.projected_opponent_traj.detections.pop(0)
                                    self.traversed_distance += self.trav_dist
                                    self.first_point = False
                                    self.points_in_lap += 1

                                    mrk_msg = self._opp_to_marker(proj_opp=proj_opponent, id=self.marker_count, delete_bool=False)
                                    if len(self.mrk_array_msg.markers) > marker_max:
                                        del_mrk = self.mrk_array_msg.markers[0]
                                        self.mrk_array_msg.markers.pop(0)
                                        self.mrk_array_msg.markers.pop(0)

                                        del_mrk.action = Marker.DELETEALL
                                        self.mrk_array_msg.markers.append(del_mrk)
                                        self.mrk_array_msg.markers.append(mrk_msg)
                                    else:
                                        self.mrk_array_msg.markers.append(mrk_msg)
                                    self.marker_pub.publish(self.mrk_array_msg)
                                    self.marker_count += 1
                    self.consecutive_points_off_opptraj = 0

                # lap complete
                if self.traversed_distance > (track_length / 2):
                    self.lap_count += 0.5

                    # delete first point of the projected opponent trajectory since the velocity is not known
                    if self.initial_lap:
                        self.initial_lap = False
                        # check for a large s gap between consecutive points
                        for i in range(len(self.projected_opponent_traj.detections) - 1):
                            if (self.projected_opponent_traj.detections[i + 1].s - self.projected_opponent_traj.detections[i].s) % self.track_length > 2.5:
                                self.initial_lap = True
                                start_index = i + 1
                                break
                        if self.initial_lap:  # start over from start_index
                            # remove points before start_index
                            for i in range(start_index):
                                self.projected_opponent_traj.detections.pop(0)

                            if len(self.projected_opponent_traj.detections) > 0:
                                self.index = self.get_index(ego_s_sorted, self.projected_opponent_traj.detections[-1].s)
                                self.points_in_lap = self.points_in_lap - start_index
                                self.lap_count = 0
                                # reset traversed distance
                                self.traversed_distance = (self.projected_opponent_traj.detections[-1].s - self.projected_opponent_traj.detections[0].s) % self.track_length
                            else:
                                # reset everything
                                self.projected_opponent_traj = ProjOppTraj()
                                self.raw_opponent_traj = np.zeros((number_of_wpnts, 11))
                                self.traversed_distance = 0
                                self.points_in_lap = 0
                                self.lap_count = 0
                                self.index = None
                                self.first_point = True

                    if not self.initial_lap:
                        self.projected_opponent_traj.nrofpoints = self.points_in_lap
                        self.projected_opponent_traj.lapcount = self.lap_count
                        self.projected_opponent_traj.opp_is_on_trajectory = True
                        opp_traj_count_old = self.opp_traj_count

                        # publish projected opponent trajectory
                        self.proj_opponent_trajectory_pub.publish(self.projected_opponent_traj)

                        # reset (make last point of old half lap the first point of the new half lap)
                        self.projected_opponent_traj = ProjOppTraj()
                        self.projected_opponent_traj.detections.append(proj_opponent)
                        self.raw_opponent_traj = np.zeros((number_of_wpnts, 11))
                        self.raw_opponent_traj[self.index] = opponent
                        self.points_in_lap = 1
                        self.traversed_distance = 0

    # ###################### HELPER FUNCTIONS ###################### #
    # Everything below is untouched algorithm logic from the ROS1 original,
    # aside from the .to_sec() -> _stamp_to_sec() timestamp fix and marker
    # header.stamp addition noted inline.

    def find_nearest_dyn_obstacle(self, obstacle_array: ObstacleArray, position_in_map_frenet: np.ndarray, track_length: float):
        """Find the nearest dynamic obstacle and return the obstacle and the obstacle message"""

        if len(obstacle_array.obstacles) > 0 and len(position_in_map_frenet):
            allowed_distance = 4
            timestanp = obstacle_array.header.stamp
            closest_opp = track_length
            for obstacle in obstacle_array.obstacles:
                opponent_dist = (obstacle.s_start - position_in_map_frenet[0]) % track_length
                if opponent_dist <= closest_opp and not obstacle.is_static:
                    closest_opp = opponent_dist
                    opponent_static = obstacle.is_static
                    opponent_s = obstacle.s_center
                    opponent_d = obstacle.d_center
                    opponent_vs = obstacle.vs
                    opponent_vd = obstacle.vd
                    opponent_visible = obstacle.is_visible
                    s_var = obstacle.s_var
                    d_var = obstacle.d_var
                    vs_var = obstacle.vs_var
                    vd_var = obstacle.vd_var
                    opponent = [opponent_s, opponent_d, opponent_vs, opponent_vd, opponent_static, opponent_visible,
                                timestanp, s_var, d_var, vs_var, vd_var]  # s, d, vs, vd, is_static, is_visible, timestamp, s_var, d_var, vs_var, vd_var
                    # ROS1: opponent[6].to_sec(). ROS2 header.stamp is a plain
                    # builtin_interfaces/Time (sec/nanosec), not an object with
                    # a .to_sec() method -- converted manually here.
                    opponent[6] = self._stamp_to_sec(opponent[6])  # convert timestamp to seconds (not supported by np array otherwise)
                    allowed_distance = 6  # if we found an opponent we allow a bigger distance to the next opponent (variable)
                else:
                    opponent = None

                if closest_opp > allowed_distance:  # if the closest opponent is more than xm away we do not want to start trailing
                    opponent = None
        else:
            opponent = None

        return opponent

    def check_if_opponent_is_on_predicted_trajectory(self, proj_opponent: ProjOppPoint, consecutive_points_off_opptraj: int, opponent_trajectory: OpponentTrajectory):
        """Check if the opponent is on the predicted trajectory"""
        # find corresponding oppwpnt to s value of opponent
        closest_oppwpnt = None
        for oppwpnt in self.opponent_trajectory.oppwpnts:
            if oppwpnt.s_m - proj_opponent.s > 0 and closest_oppwpnt is None:
                closest_oppwpnt = oppwpnt
        if closest_oppwpnt is not None:
            if abs(closest_oppwpnt.d_m - proj_opponent.d) < 0.3:  # if the opponent is within 30cm of the predicted trajectory we assume that the prediction is correct (variable)
                consecutive_points_off_opptraj = 0
            else:
                consecutive_points_off_opptraj += 1
        return consecutive_points_off_opptraj

    def get_index(self, ego_s_sorted: list, opponent_s: float) -> int:
        """Get the index of the ego vehicle's s position that is closest to the opponent's s position"""

        index = 0
        for i in range(len(ego_s_sorted)):
            if ego_s_sorted[i] > opponent_s:
                index = i
                break
        return index

    def project_opponent_trajectory(self, old_index: int, index: int, raw_opponent_traj: np.ndarray, proj_opponent_traj: ProjOppTraj, trav_dist: float, track_length: float, first_point: bool = False, bound_left: list = None, bound_right: list = None):
        """Make list of all opponent positions and velocities and return the list"""

        delta_time = 0
        opp_vs = 0
        opp_vd = 0
        trav_dist = 0
        publish_flag = False
        # For first point only do this
        projected_opponent = ProjOppPoint()
        projected_opponent.s = raw_opponent_traj[index][0]
        projected_opponent.d = raw_opponent_traj[index][1]
        projected_opponent.vs = 0.0
        projected_opponent.vd = 0.0
        # ROS1: int(...) into a bool field was tolerated at assignment time.
        # ROS2's generated message classes type-check field assignment more
        # strictly, so this needs an actual bool here, not a 0/1 int.
        projected_opponent.is_static = bool(raw_opponent_traj[index][4])
        projected_opponent.is_visible = bool(raw_opponent_traj[index][5])
        projected_opponent.time = raw_opponent_traj[index][6]
        projected_opponent.s_var = raw_opponent_traj[index][7]
        projected_opponent.d_var = raw_opponent_traj[index][8]
        projected_opponent.vs_var = raw_opponent_traj[index][9]
        projected_opponent.vd_var = raw_opponent_traj[index][10]

        discard_flag = False
        if not first_point:
            diff_s = raw_opponent_traj[index][0] - raw_opponent_traj[old_index][0]
            diff_d = raw_opponent_traj[index][1] - raw_opponent_traj[old_index][1]
            delta_time, discard_flag = self._get_delta_time(old_index=old_index, index=index, opponent=raw_opponent_traj)

            # check if we are going "backwards" in the s direction we dicard this point to avoid duplicate points (no negativ s velicity possible for opponent)
            if diff_s < 0 and abs(diff_s) < self.treshold:
                discard_flag = True

            # around the origin
            elif diff_s < 0 and abs(diff_s) > self.treshold:
                diff_s = diff_s % track_length
                if len(proj_opponent_traj.detections) > 0:
                    opp_vs = proj_opponent_traj.detections[-1].vs  # do this since track_length is not very accurate (could also ignore this point)
                else:
                    discard_flag = True
                opp_vd = diff_d / delta_time
                trav_dist += diff_s

            # normal case were s is increasing with time
            else:
                opp_vs = diff_s / delta_time
                opp_vd = diff_d / delta_time
                trav_dist += diff_s

            # Add projected velocity to the projected opponent
            projected_opponent.vs = opp_vs
            projected_opponent.vd = opp_vd

            # check if opp is on the track
            if projected_opponent.d < 0:
                if abs(projected_opponent.d) > bound_right[index]:
                    discard_flag = True
            else:
                if projected_opponent.d > bound_left[index]:
                    discard_flag = True

            # leave out points where velocity or acceleration is over the threshold
            curr_vel = np.linalg.norm([raw_opponent_traj[index][2], raw_opponent_traj[index][3]])
            old_vel = np.linalg.norm([raw_opponent_traj[old_index][2], raw_opponent_traj[old_index][3]])
            delta_velocity = abs(curr_vel - old_vel) / delta_time
            if not discard_flag and (np.sqrt(opp_vs**2 + opp_vd**2) > 15 or delta_velocity > 20):
                discard_flag = True

            if diff_s > 1 and self.lap_count >= 1:  # if detections are more than 1m apart (variable)
                discard_flag = True
                first_point = True
                publish_flag = True

        return trav_dist, projected_opponent, discard_flag, first_point, publish_flag

    def _get_delta_time(self, old_index: int, index: int, opponent: np.ndarray):
        """Get the delta time between two points in the opponent trajectory"""

        delta_time = opponent[index][6] - opponent[old_index][6]
        discard = False
        if delta_time < 0.01:
            discard = True
            delta_time = 0.04
        return delta_time, discard

    def _opp_to_marker(self, proj_opp: ProjOppPoint, id: int, delete_bool: bool = False) -> Marker:
        """Convert the opponent position to a marker"""
        cartesian_position = self.converter.get_cartesian(proj_opp.s, proj_opp.d)
        # Create a cylindrical marker to represent the opponent in RViz
        marker = Marker()
        marker.header.frame_id = "map"  # Set the frame ID
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD if not delete_bool else Marker.DELETE
        marker.pose.position.x = cartesian_position[0]
        marker.pose.position.y = cartesian_position[1]
        marker.pose.position.z = 0.0
        marker.scale.x = 0.3  # Adjust the size of the cylinder as needed
        marker.scale.y = 0.3
        marker.scale.z = 1.0
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 1.0
        marker.color.a = 1.0
        marker.id = id  # Give each marker an ID
        return marker


def main(args=None):
    rclpy.init(args=args)
    node = OpponentTrajectoryNode()
    # MultiThreadedExecutor is required here (not just rclpy.spin(node)) --
    # see the callback-group note in __init__: the bounded blocking wait
    # inside the main-loop timer callback needs subscriptions to keep firing
    # concurrently, which a single-threaded executor cannot do.
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
