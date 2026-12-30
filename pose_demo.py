import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer

SCENE = (Path(__file__).parent / "third_party" / "mujoco_menagerie"
         / "unitree_go2" / "scene.xml")
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)
KP, KD = 50.0, 0.5
LOW, HIGH = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]


def pose(thigh, calf):
    return np.array([0.0, thigh, calf] * 4)   # same angles on all 4 legs


HOME = pose(0.9, -1.8)
CROUCH = pose(1.2, -2.4)
TALL = pose(0.6, -1.2)
LIFT = HOME.copy()
LIFT[1], LIFT[2] = 1.3, -2.6   # fold the front-left leg only

SEQUENCE = [("home", HOME), ("crouch", CROUCH), ("tall", TALL),
            ("home", HOME), ("lift front-left", LIFT), ("home", HOME)]

mujoco.mj_resetDataKeyframe(model, data, 0)
dt = model.opt.timestep

with mujoco.viewer.launch_passive(model, data) as viewer:
    previous = HOME
    for name, goal in SEQUENCE:
        print("Moving to:", name)
        for step in range(int(3.0 / dt)):
            if not viewer.is_running():
                break
            start = time.time()
            blend = min(1.0, step * dt / 1.0)        # 0 to 1 over one second
            target = previous + blend * (goal - previous)
            torque = KP * (target - data.qpos[7:]) - KD * data.qvel[6:]
            data.ctrl[:] = np.clip(torque, LOW, HIGH)
            mujoco.mj_step(model, data)
            if step % 10 == 0:
                viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - start)))
        print(f"  height={data.qpos[2]:.3f} m  upright(w)={data.qpos[3]:.3f}")
        previous = goal
        print(f"  height={data.qpos[2]:.3f} m  upright(w)={data.qpos[3]:.3f}")
        previous = goal

    # new: keep the window open until you close it
    print("Done. Close the window to exit.")
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.05)
time.sleep(1.0)