
## new massages have been added
flagging a **downstream consequence for Step 3**: the four affected nodes will need `from predictive_spliner.msg import ProjOppTraj, ProjOppPoint` instead of `from f110_msgs.msg import ProjOppTraj, ProjOppPoint` once their imports get converted — noted now so it isn't missed later.

## needed ccma module 
**ccma** — no files to create on our end (it's not vendored code), but the exact commands are documented in `package.xml`:
```bash
git submodule add https://github.com/ForzaETH/ccma.git <path-of-your-choice>/ccma
pip install -e <path-of-your-choice>/ccma --break-system-packages
```
Run these from your actual `ros2-jazzy` workspace root (not from inside this package) — I can't execute a `git submodule add` meaningfully from this sandbox since it only has this one package's files, not your full workspace/repo. `from ccma import CCMA` needs no code changes once that's in place.

## Frenet Converter Architecture 
As noted in your `package.xml` comments, the ROS1 `frenet_conversion.srv` (service calls) has been merged into an in-process Python class `FrenetConverter` in ROS2. Step 3 will need to replace `rospy.ServiceProxy` calls with direct method calls to this class.