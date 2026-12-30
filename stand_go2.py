from pathlib import Path
import numpy as np
import mujoco


SCENE = (Path(__file__).parent / "third_party" / "mujoco_menagerie"
         / "unitree_go2" / "scene.xml")
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

HOME_JOINTS = model.key_qpos[0, 7:]  # The first keyframe is the "home" pose.

kp = 50.0 
KD = 2.0
TORQUE_LOW= model.actuator_ctrlrange[:, 0]
TORQUE_HIGH = model.actuator_ctrlrange[:, 1]

def pd_torque(data, target):
    angle = data.qpos[7:]  
    speed= data.qvel[6:]
    torque = kp * (target - angle) - KD * speed
    return np.clip(torque, TORQUE_LOW, TORQUE_HIGH)

mujoco.mj_resetDataKeyframe(model, data, 0)

SIM_SECIONDS = 3.0
steps = int(SIM_SECIONDS / model.opt.timestep)
print_every = int(0.5 / model.opt.timestep)

for step in range(steps):
    data.ctrl[:] = pd_torque(data, HOME_JOINTS)
    mujoco.mj_step(model, data)
    if step % print_every == 0:
        worst = np.abs(HOME_JOINTS - data.qpos[7:]).max()
        print(f"t={data.time:4.2f}s height={data.qpos[2]:.3f}m"
              f"upright(w)={data.qpos[3]:.3f} worst joint error={worst:.3f}rad")