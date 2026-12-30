import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

SCENE = (Path(__file__).parent / "third_party" / "mujoco_menagerie"
         / "unitree_go2" / "scene.xml")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

HOME_JOINTS = model.key_qpos[0][7:].copy()   # target pose: the "home" joints

KP = 50.0   # spring stiffness
KD = 0.5    # damper strength
TORQUE_LOW = model.actuator_ctrlrange[:, 0]
TORQUE_HIGH = model.actuator_ctrlrange[:, 1]


def pd_torque(data, target):
    angle = data.qpos[7:]
    speed = data.qvel[6:]
    torque = KP * (target - angle) - KD * speed
    return np.clip(torque, TORQUE_LOW, TORQUE_HIGH)


mujoco.mj_resetDataKeyframe(model, data, 0)

with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    while viewer.is_running():
        loop_start = time.time()

        data.ctrl[:] = pd_torque(data, HOME_JOINTS)
        mujoco.mj_step(model, data)

        step += 1
        if step % 10 == 0:          # redraw every 10 physics steps (50 times per second)
            viewer.sync()

        # Wait so the simulation runs in real time, not faster.
        spare = model.opt.timestep - (time.time() - loop_start)
        if spare > 0:
            time.sleep(spare)