#!/usr/bin/env python3
"""
Predictor opponent trajectory (GP-based opponent trajectory regression) --
ROS2 Jazzy port.

Step 3 scope only: rospy -> rclpy "shell" conversion (node boilerplate,
pub/sub, timers, logging, parameters). The GP regression / Frenet-frame math
itself (predict_opponent_trajectory) is untouched from the ROS1 original.

See the inline comments on each divergence below for anything that doesn't
map 1:1 from ROS1 -> ROS2.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from f110_msgs.msg import ObstacleArray, OpponentTrajectory, Obstacle, Wpnt, OppWpnt, WpntArray
# ProjOppTraj/ProjOppPoint aren't present in f110_msgs on ros2-jazzy -- they
# were ported into predictive_spliner/msg instead (see Step 2 notes /
# package.xml comments). This is one of the four affected nodes.
from predictive_spliner.msg import ProjOppTraj, ProjOppPoint
from visualization_msgs.msg import Marker, MarkerArray
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from sklearn.gaussian_process import GaussianProcessRegressor
from scipy.interpolate import UnivariateSpline
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel
import time
from collections import defaultdict
from sklearn.utils import check_random_state, check_array
from scipy.optimize import fmin_cg
from scipy.optimize import fmin_l_bfgs_b

# frenet_converter (ROS1 package) -> frenet_conversion (ROS2 package), same
# FrenetConverter class. This node already used the direct-class pattern in
# ROS1 (not the old frenet_conversion.srv/ServiceProxy pattern), so only the
# import path changes here -- no service-to-method-call rewrite needed.
from frenet_conversion.frenet_converter import FrenetConverter


class GaussianProcessOppTraj(Node):
    """
    NOTE (node-name collision -- flagging, not silently resolving):
    The ROS1 source called `rospy.init_node('gaussian_process_opp_traj',
    anonymous=True)`. A *different*, already-converted node script in this
    same package -- gaussian_process_opp_traj.py -- also registers itself as
    'gaussian_process_opp_traj' (and happens to reuse the same class name).
    rclpy has no equivalent of ROS1's `anonymous=True`, which used to
    auto-suffix the runtime node name specifically to dodge this kind of
    collision. Launching both node scripts in the same ROS2 graph without an
    explicit remap (e.g. `--ros-args -r __node:=predictor_opponent_trajectory`
    on one of them) will fail. Left as a literal, faithful port of this
    file's own ROS1 name here -- flagging for the team to resolve (rename one
    node, or remap at launch) at Step 5/integration time rather than picking
    a new name unilaterally.
    """

    def __init__(self):
        super().__init__('gaussian_process_opp_traj')

        self.qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.opp_traj = OpponentTrajectory()
        self.opp_traj_gp = OpponentTrajectory()
        self.opp_positions_in_map_frenet = []  # testing with Rosbag

        # --- State that used to be local variables inside the ROS1
        # `while not rospy.is_shutdown(): proj_opp_traj = wait_for_message(...)`
        # loop in get_gp_opp_traj(). rclpy's default single-threaded executor
        # has no equivalent of blocking rospy.wait_for_message() inside a loop
        # without starving every other subscription's callback, so that loop
        # body becomes the /proj_opponent_trajectory subscription callback
        # below, and everything that needs to persist across "iterations"
        # (i.e. across incoming messages) becomes self.* state here instead
        # of a local variable.
        self.waypoints = None
        self.glb_wpnts = None
        self.track_length = None
        self.converter = None
        self.kernel_d = None
        self.max_velocity = None
        self.ego_s_doublelap = None
        self.lap_count = None
        self.opponent_trajectory = None  # populated by opp_traj_cb
        self.proj_opp_traj = None  # populated by proj_opp_traj_cb (kept for parity -- unused downstream in ROS1 too)

        # One-time setup (kernel definition + FrenetConverter init +
        # max_velocity + ego_s_original/ego_s_doublelap) -- equivalent of
        # ROS1's initialize_converter() call in __init__ plus the pre-loop
        # setup block at the top of get_gp_opp_traj(). ROS1 gated all of this
        # behind two separate blocking rospy.wait_for_message("/global_waypoints",
        # ...) calls; here it runs once, synchronously, the first time
        # /global_waypoints arrives, guarded by this flag.
        self._gp_ready = False

        # Subscribers
        self.create_subscription(ProjOppTraj, '/proj_opponent_trajectory', self.proj_opp_traj_cb, self.qos)
        self.create_subscription(WpntArray, '/global_waypoints', self.glb_wpnts_cb, self.qos)
        # NOTE: kept from ROS1 ("testing with Rosbag" comment on the original
        # subscriber) -- this node both subscribes to AND publishes on
        # /opponent_trajectory. That's an intentional inherited quirk (lets a
        # recorded rosbag seed self.opponent_trajectory for playback testing),
        # not something introduced by this port -- flagging since it does
        # mean the node can receive its own published output if a bag is
        # played back while the node is live.
        self.create_subscription(OpponentTrajectory, '/opponent_trajectory', self.opp_traj_cb, self.qos)

        # Publishers
        self.opp_traj_gp_pub = self.create_publisher(OpponentTrajectory, '/opponent_trajectory', self.qos)
        self.opp_traj_marker_pub = self.create_publisher(MarkerArray, '/opponent_traj_markerarray', self.qos)

        self.get_logger().info('[GP Opp Traj] Waiting for global waypoints and opponent trajectory...')

    ### Callbacks ###
    def proj_opp_traj_cb(self, data: ProjOppTraj):
        """
        Equivalent of the ROS1 main loop body in get_gp_opp_traj(): each
        incoming message here used to be one
        `rospy.wait_for_message('/proj_opponent_trajectory', ProjOppTraj)`
        iteration inside `while not rospy.is_shutdown()`. Every message now
        drives one run of that same logic.
        """
        self.proj_opp_traj = data

        if not self._gp_ready or self.opponent_trajectory is None:
            # Global-waypoints setup (kernel/converter/ego_s) and/or the
            # first /opponent_trajectory message haven't arrived yet -- ROS1
            # blocked on both via wait_for_message() before ever reaching
            # this point; here we just skip until both are available.
            return

        proj_opp_traj = data
        oppwpnts_list = self.opponent_trajectory.oppwpnts
        self.lap_count = proj_opp_traj.lapcount
        opp_on_traj = proj_opp_traj.opp_is_on_trajectory
        nr_of_points = proj_opp_traj.nrofpoints

        if opp_on_traj == False and len(proj_opp_traj.detections) != 0:
            oppwpnts_list, opp_traj_marker_array = self.predict_opponent_trajectory(
                ego_s_doublelap=self.ego_s_doublelap,
                proj_opp_detections=proj_opp_traj.detections,
                oppwpnts_list=oppwpnts_list,
            )
            opp_traj_gp_msg = self.make_opponent_trajectory_msg(
                oppwpnts_list=oppwpnts_list, lap_count=self.lap_count, raw_oppenent_traj_msg=proj_opp_traj,
            )
            # Publish
            self.opp_traj_gp_pub.publish(opp_traj_gp_msg)
            self.opp_traj_marker_pub.publish(opp_traj_marker_array)

    def glb_wpnts_cb(self, data):
        self.waypoints = np.array([[wpnt.x_m, wpnt.y_m] for wpnt in data.wpnts])
        self.glb_wpnts = data
        self.track_length = data.wpnts[-1].s_m

        if not self._gp_ready:
            self._setup_gp(data)

    def opp_traj_cb(self, data: OpponentTrajectory):
        self.opponent_trajectory = data

    ### Functions ###
    def initialize_converter(self) -> bool:
        # NOTE: return type annotation is `-> bool` in the ROS1 original even
        # though a FrenetConverter instance is returned, not a bool -- a
        # pre-existing annotation mistake, not something introduced by this
        # port. Left as-is (Python doesn't enforce type hints at runtime) to
        # keep this a faithful shell conversion; flagging rather than
        # silently "fixing" it.

        """Initialize the FrenetConverter object"""

        # Initialize the FrenetConverter object
        converter = FrenetConverter(self.waypoints[:, 0], self.waypoints[:, 1])
        self.get_logger().info("[Tracking] initialized FrenetConverter object")

        return converter

    def _setup_gp(self, global_wpnts: WpntArray):
        """
        One-time setup, run the first time /global_waypoints arrives.
        Equivalent to ROS1's blocking initialize_converter() call in
        __init__ plus the pre-loop setup block at the top of
        get_gp_opp_traj() (kernel definition, FrenetConverter init,
        max_velocity, ego_s_original/ego_s_doublelap).
        """
        # Define the constant kernels with a lower bound for the constant_value parameter
        constant_kernel1_d = ConstantKernel(constant_value=0.5, constant_value_bounds=(1e-6, 1e3))
        constant_kernel2_d = ConstantKernel(constant_value=0.2, constant_value_bounds=(1e-6, 1e3))

        # Define the Gaussian Process kernel
        self.kernel_d = constant_kernel1_d * Matern(length_scale=1.0, nu=3/2) + constant_kernel2_d * WhiteKernel(noise_level=1)

        self.converter = self.initialize_converter()

        self.max_velocity = max([wnpt.vx_mps for wnpt in global_wpnts.wpnts])
        ego_s_original = [wnpt.s_m for wnpt in global_wpnts.wpnts]
        ego_s_original.pop()  # pop last point of original ego_s since it is double
        ego_s_doublelap = ego_s_original.copy()
        for i in range(len(ego_s_original)):
            ego_s_doublelap.append(ego_s_original[i] + self.track_length)
        self.ego_s_doublelap = ego_s_doublelap

        self._gp_ready = True

    #Helper Functions

    def predict_opponent_trajectory(self, ego_s_doublelap: list, proj_opp_detections: list, oppwpnts_list: list):

        """Make a prediction of how the opponent will return to his trajectory"""
        #expand oppwpnts_list to a double lap
        oppwpnts_list_doublelap = oppwpnts_list.copy()

        for i in range(len(oppwpnts_list)):
            new_oppwpnts = OppWpnt()
            new_oppwpnts.x_m = oppwpnts_list[i].x_m
            new_oppwpnts.y_m = oppwpnts_list[i].y_m
            new_oppwpnts.s_m = oppwpnts_list[i].s_m+self.track_length
            new_oppwpnts.d_m = oppwpnts_list[i].d_m
            new_oppwpnts.proj_vs_mps = oppwpnts_list[i].proj_vs_mps
            new_oppwpnts.vd_mps = oppwpnts_list[i].vd_mps
            oppwpnts_list_doublelap.append(new_oppwpnts)
        around_origin = False
        for i in range(len(proj_opp_detections)-1):
            if  abs(proj_opp_detections[i].s - proj_opp_detections[i+1].s) > self.track_length/2 or around_origin:
                proj_opp_detections[i+1].s = proj_opp_detections[i+1].s+self.track_length
                around_origin = True

        nr_of_points_to_merge = 15
        gap = 7
        nr_of_detections = len(proj_opp_detections)
        last_s_of_detections = proj_opp_detections[-1].s

        first_index = nr_of_detections-min(nr_of_points_to_merge,nr_of_detections)

        opponent_s_sorted= [proj_opp_detections[i].s for i in range(first_index,nr_of_detections)]
        opponent_d_sorted= [proj_opp_detections[i].d for i in range(first_index,nr_of_detections)]
        opponent_vs_sorted= [proj_opp_detections[i].vs for i in range(first_index,nr_of_detections)]
        opponent_vd_sorted= [proj_opp_detections[i].vd for i in range(first_index,nr_of_detections)]
        counter = 0
        for i in range(len(oppwpnts_list_doublelap)):
            if oppwpnts_list_doublelap[i].s_m > last_s_of_detections+gap and counter < nr_of_points_to_merge:
                opponent_s_sorted.append(oppwpnts_list_doublelap[i].s_m)
                opponent_d_sorted.append(oppwpnts_list_doublelap[i].d_m)
                opponent_vs_sorted.append(oppwpnts_list_doublelap[i].proj_vs_mps)
                opponent_vd_sorted.append(oppwpnts_list_doublelap[i].vd_mps)
                counter = counter+1
        last_s_prediction = opponent_s_sorted[-1]
        first_s_prediction = opponent_s_sorted[0]

        opponent_s_sorted_reshape = np.array(opponent_s_sorted).reshape(-1, 1)
        opponent_d_sorted_reshape = np.array(opponent_d_sorted).reshape(-1, 1)
        opponent_vs_sorted_reshape = np.array(opponent_vs_sorted).reshape(-1, 1)
        opponent_vd_sorted_reshape = np.array(opponent_vd_sorted).reshape(-1, 1)

        s_pred = []
        for i in range (len(ego_s_doublelap)):
            if ego_s_doublelap[i] <= last_s_prediction and ego_s_doublelap[i] >= first_s_prediction:
                s_pred.append(ego_s_doublelap[i])


        def optimizer_wrapper(obj_func, initial_theta, bounds):
            solution, function_value, _ = fmin_l_bfgs_b(obj_func, initial_theta, bounds=bounds)
            return solution, function_value

        gpr_d = GaussianProcessRegressor(kernel=self.kernel_d, optimizer=optimizer_wrapper)


        # Fit the GPR model to the data
        gpr_d.fit(opponent_s_sorted_reshape, opponent_d_sorted_reshape)

        # Define a range of s values for prediction
        s_pred_reshape = np.array(s_pred).reshape(-1, 1)

        # Make predictions using the GPR model
        d_pred, sigma_d = gpr_d.predict(s_pred_reshape, return_std=True)

        resampled_opponent_d = d_pred
        #resampled_opponent_vs = np.interp(s_pred, opponent_s_sorted, opponent_vs_sorted)
        resampled_opponent_vd = np.interp(s_pred, opponent_s_sorted, opponent_vd_sorted)

        ego_s=[s_pred[i]%self.track_length for i in range(len(s_pred))]


        resampled_wpnts_xy = self.converter.get_cartesian(ego_s , resampled_opponent_d.tolist())

        # replace all the entries where i have a corresponding ego_s with the predicted values
        i=0

        for i in range(len(oppwpnts_list)):
                for j in range(len(ego_s)):
                    if abs(ego_s[j]-oppwpnts_list[i].s_m) < 1e-8:
                        oppwpnts_list[i].x_m = resampled_wpnts_xy[0][j]
                        oppwpnts_list[i].y_m = resampled_wpnts_xy[1][j]
                        oppwpnts_list[i].d_m = resampled_opponent_d[j]
                        #oppwpnts_list[i].proj_vs_mps = resampled_opponent_vs[j]
                        oppwpnts_list[i].vd_mps = resampled_opponent_vd[j]
                        oppwpnts_list[i].d_var = sigma_d[j]
                        oppwpnts_list[i].vs_var = 69
        opp_traj_marker_array = self._visualize_opponent_wpnts(oppwpnts_list=oppwpnts_list)
        return oppwpnts_list , opp_traj_marker_array

    def make_opponent_trajectory_msg(self, oppwpnts_list: list, lap_count: int, raw_oppenent_traj_msg: ObstacleArray):

        """Make the opponent trajectory message and return it"""

        opponent_trajectory_msg = OpponentTrajectory()
        # NOTE: std_msgs/Header no longer has a `seq` field in ROS2 (it was
        # removed from the message, not just renamed) -- lap_count is already
        # carried by the message's own `lap_count` field below, so nothing is
        # lost by dropping the old `header.seq = lap_count` assignment.
        opponent_trajectory_msg.header.stamp = self.get_clock().now().to_msg()
        opponent_trajectory_msg.header.frame_id = "opponent_trajectory"
        opponent_trajectory_msg.lap_count = lap_count
        opponent_trajectory_msg.oppwpnts = oppwpnts_list

        return opponent_trajectory_msg

    def _visualize_opponent_wpnts(self, oppwpnts_list: list):

        """Visualize the resampled opponent trajectory as a marker array"""
        opp_traj_marker_array = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        i=0
        for i in range(len(oppwpnts_list)):
            marker_height = oppwpnts_list[i].proj_vs_mps/self.max_velocity

            # NOTE: ROS1 built this via `Marker(header=rospy.Header(frame_id="map"), id=i, type=Marker.CYLINDER)`.
            # rospy.Header doesn't exist in ROS2 (there's no direct
            # equivalent constructor shortcut used here); header/id/type are
            # set as plain field assignments instead, matching the
            # already-ported nodes' convention in this package. ROS1 also
            # never set marker.header.stamp -- added here since it's normally
            # required for RViz/TF-aware consumers and every other converted
            # node in this package sets it.
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = stamp
            marker.id = i
            marker.type = Marker.CYLINDER
            marker.pose.position.x = oppwpnts_list[i].x_m
            marker.pose.position.y = oppwpnts_list[i].y_m
            marker.pose.position.z = marker_height/2
            marker.pose.orientation.w = 1.0
            marker.scale.x = min(max(5 * oppwpnts_list[i].d_var, 0.07),0.7)
            marker.scale.y = min(max(5 * oppwpnts_list[i].d_var, 0.07),0.7)
            marker.scale.z = marker_height
            if oppwpnts_list[i].vs_var == 69:
                marker.color.a = 0.8
                marker.color.r = 1.0
                marker.color.g = 0.0
                marker.color.b = 0.0
            else:
                marker.color.a = 1.0
                marker.color.r = 1.0
                marker.color.g = 1.0
                marker.color.b = 0.0
            opp_traj_marker_array.markers.append(marker)#frenpy


        return opp_traj_marker_array


def main(args=None):
    rclpy.init(args=args)
    node = GaussianProcessOppTraj()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
