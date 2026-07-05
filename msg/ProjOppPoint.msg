# Ported from ForzaETH race_stack ROS1 f110_msgs (main branch,
# f110_utils/libs/f110_msgs/msg/ProjOppPoint.msg). Confirmed NOT present in
# the ros2-jazzy branch's f110_msgs package -- hosted locally in
# predictive_spliner/msg/ instead of patching the external f110_msgs
# dependency.
#
# Velocities are projected onto ego race line

float64 s
float64 d
float64 vs
float64 vd
bool is_static
bool is_visible
float64 time
float64 s_var
float64 d_var
float64 vs_var
float64 vd_var
