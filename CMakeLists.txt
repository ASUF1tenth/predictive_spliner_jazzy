cmake_minimum_required(VERSION 3.8)
project(predictive_spliner)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# --------------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------------
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

# CONFIRMED against github.com/ForzaETH/race_stack@ros2-jazzy: both are real,
# buildable packages there (f110_msgs = ament_cmake/rosidl; frenet_conversion
# = ament_python). Neither is needed at CMake configure time for THIS
# package though -- f110_msgs/frenet_conversion are only imported at runtime
# by the (still-unconverted) Python nodes in src/, so no find_package() call
# is actually required here yet. They're declared as exec_depend in
# package.xml instead. This comment intentionally left as documentation for
# Step 3, when node imports get touched.

# --------------------------------------------------------------------------
# Message generation. Own messages: OTSection, OTSections. Also hosts
# ProjOppPoint/ProjOppTraj, ported from ROS1 f110_msgs since they're absent
# from the ros2-jazzy f110_msgs package (see msg/*.msg header comments).
# rosidl_generate_interfaces replaces catkin's add_message_files +
# generate_messages. Unlike ROS1, there is no separate "generate_messages"
# call -- this single macro produces C++, Python, and typesupport code.
# --------------------------------------------------------------------------
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/OTSection.msg"
  "msg/OTSections.msg"
  "msg/ProjOppPoint.msg"
  "msg/ProjOppTraj.msg"
  DEPENDENCIES std_msgs
)
# NOTE: ProjOppPoint/ProjOppTraj are ported here from ROS1 f110_msgs (see
# msg/*.msg header comments) -- confirmed absent from the ros2-jazzy
# f110_msgs package itself, so they live in predictive_spliner instead of
# patching that external dependency. ProjOppTraj.msg's "ProjOppPoint[]
# detections" field resolves to predictive_spliner/msg/ProjOppPoint since
# both are generated in this same rosidl_generate_interfaces() call --
# no cross-package DEPENDENCIES entry needed for that reference.

# --------------------------------------------------------------------------
# Python nodes
# ament_cmake_python allows an ament_cmake (mixed) package to install Python
# scripts as ROS2 executables, same one-package layout the ROS1 catkin
# package used (src/ scripts, no separate _msgs package).
#
# NOTE: these are still the unconverted rospy scripts at this stage (Step 1
# is packaging only). They are installed so the package structure is
# complete and buildable in shape; the scripts themselves get rclpy-ported
# in Step 3.
# --------------------------------------------------------------------------
install(PROGRAMS
  src/collision_prediction.py
  src/dynamic_collision_server.py
  src/dynamic_sqp_server.py
  src/gaussian_process_opp_traj.py
  src/opponent_trajectory.py
  src/predictor_opponent_trajectory.py
  src/sqp_avoidance_node.py
  src/update_waypoints.py
  DESTINATION lib/${PROJECT_NAME}
)

# --------------------------------------------------------------------------
# Non-code assets carried over from the ROS1 package.
# cfg/ still holds the ROS1 dynamic_reconfigure .cfg files at this stage --
# they are installed as reference only and will be replaced by Step 4's
# rclpy parameter declarations (dynamic_reconfigure itself has no ROS2
# build-time equivalent, so there is no generate_dynamic_reconfigure_options()
# call here).
# --------------------------------------------------------------------------
install(DIRECTORY
  cfg
  misc
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
