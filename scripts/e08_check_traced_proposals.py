"""Independent posterior oracle for every nonfinite traced proposal."""
import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import e08_m1_validation as v
import jax,jax.numpy as jnp,numpy as np
target,evidence=v.validate_target('lcbinint',.4)
observed=np.asarray(evidence['observed_flux'])
def oracle(z):
    residual=(observed-np.exp(z[1])*v.reference_curve(.01*z[0],.4)-z[2])/v.SIGMA
    return -.5*np.dot(z,z)-1.5*np.log(2*np.pi)-.5*np.dot(residual,residual)-len(v.TIMES)*np.log(v.SIGMA*np.sqrt(2*np.pi))
evaluate=jax.jit(jax.value_and_grad(target.log_density))
for line in Path(sys.argv[1]).read_text().splitlines():
    row=json.loads(line)
    if np.isfinite(row['after'][2]) and np.isfinite(row['after'][3]).all(): continue
    z=np.asarray(row['after'][0]); value,gradient=evaluate(z)
    fd=[]
    for h in [1e-3,5e-4,2.5e-4]:
        fd.append([(oracle(z+np.eye(3)[i]*h)-oracle(z-np.eye(3)[i]*h))/(2*h) for i in range(3)])
    fd=np.array(fd);extrap=(4*fd[1:]-fd[:-1])/3
    scaled=abs(extrap-np.asarray(gradient))/np.maximum(1.,abs(extrap))
    record=dict(index=row['index'],z=z.tolist(),value=float(value),reference_value=float(oracle(z)),gradient=np.asarray(gradient).tolist(),max_scaled_difference=float(scaled.max()))
    print(json.dumps(record),flush=True)
    assert np.isfinite(value) and np.isfinite(gradient).all(),record
    assert abs(float(value)-oracle(z))<1e-4 and np.all(scaled<3e-4),record
