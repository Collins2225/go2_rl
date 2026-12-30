from pathlib import Path
import mujoco

SCENE = (Path(__file__).parent / "third_party" / "mujoco_menagerie"
         / "unitree_go2" / "scene.xml")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

print("== Sizes ==")
print("nq (position numbers):", model.nq)
print("nv (velocity numbers):", model.nv)
print("nu (motors):", model.nu)
print("nsensor (sensors):", model.nsensor)
print("bodies / joints / geoms:", model.nbody, model.njnt, model.ngeom)
print("timestep (s):", model.opt.timestep)
print("gravity:", model.opt.gravity)
print("total mass (kg):", round(float(model.body_mass.sum()), 3))

print("\n== Joints ==")
for j in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
    kind = mujoco.mjtJoint(int(model.jnt_type[j])).name
    lo, hi = model.jnt_range[j]
    print(f"{j:2d} {name or '(unnamed)':14s} {kind:14s} range=[{lo:.3f}, {hi:.3f}]")

print("\n== Motors ==")
for a in range(model.nu):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
    lo, hi = model.actuator_ctrlrange[a]
    print(f"{a:2d} {name:10s} ctrl range=[{lo:.2f}, {hi:.2f}]")

# Load the saved "home" pose (keyframe 0) and turn all motors off.
mujoco.mj_resetDataKeyframe(model, data, 0)
data.ctrl[:] = 0.0
mujoco.mj_forward(model, data)

print("\n== Home pose ==")
print("base position (x, y, z):", data.qpos[:3])
print("base rotation (quaternion):", data.qpos[3:7])
print("12 joint angles:", data.qpos[7:])

# Run 2 seconds of physics with the motors OFF.
steps = int(2.0 / model.opt.timestep)
for _ in range(steps):
    mujoco.mj_step(model, data)

print("\nAfter 2 s with motors off, base height:", round(float(data.qpos[2]), 3), "m")