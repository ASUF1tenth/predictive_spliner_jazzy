# Ported from ForzaETH race_stack ROS1 f110_msgs (main branch,
# f110_utils/libs/f110_msgs/msg/ProjOppTraj.msg). Confirmed NOT present in
# the ros2-jazzy branch's f110_msgs package -- hosted locally in
# predictive_spliner/msg/ instead of patching the external f110_msgs
# dependency.

float64 lapcount
float64 nrofpoints
bool opp_is_on_trajectory
ProjOppPoint[] detections
