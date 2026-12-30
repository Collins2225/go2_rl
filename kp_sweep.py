from pathlib import Path
import numpy as np
import mujoco

SCENE = (Path(__file__).parent / "third_party" / "mujoco_menagerie"
         / "unitree_go2" / "scene.xml")

model = mujoco.MjModel.from_xml_path(str(SCENE))
HOME_JOINTS = model.key_qpos[0][7:].copy()   # target pose: the "home" joints
KD = 0.5    # damper strength
LOW = model.actuator_ctrlrange[:, 0]
HIGH = model.actuator_ctrlrange[:, 1]

for kp in  [20.0,50.0,100.0, 300.0]:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    for step in range(1000):
        torque = kp * (HOME_JOINTS - data.qpos[7:]) - KD * data.qvel[6:]
        data.ctrl[:] = np.clip(torque, LOW, HIGH)
        mujoco.mj_step(model, data)

    error = np.abs(HOME_JOINTS - data.qpos[7:]).max()
    speed = np.abs(data.qvel[6:]).max()
    print(f"Kp={kp:5.0f}  height={data.qpos[2]:.3f} m  upright(w)={data.qpos[3]:.3f}  "
          f"joint error={error:.3f} rad  joint speed={speed:.3f} rad/s")