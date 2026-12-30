import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

print("MuJoCo version:", mujoco.__version__)
print("JAX devices:", jax.devices())

XML = """
<mujoco>
  <worldbody>
    <body>
      <freejoint/>
      <geom size=".15" mass="1" type="sphere"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
mjx_model = mjx.put_model(model)


@jax.vmap
def batched_step(vel):
    data = mjx.make_data(mjx_model)
    data = data.replace(qvel=data.qvel.at[0].set(vel))
    data = mjx.step(mjx_model, data)
    return data.qpos[0]


vels = jnp.arange(0.0, 1.0, 0.01)
positions = jax.jit(batched_step)(vels)
print("shape:", positions.shape)
print("first three:", positions[:3])
print("last three:", positions[-3:])