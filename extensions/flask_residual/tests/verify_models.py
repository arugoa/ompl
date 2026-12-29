"""Independent NumPy equations and held-input replay; no parent project needed.

Equations/parameters are documented in SOURCES.md. No C++ planner is imported.
"""
import argparse
import json
from pathlib import Path
import numpy as np

def external_rhs(x, u, kind):
    x = np.atleast_2d(x)
    u = np.asarray(u).reshape(len(x), -1)
    if kind == 5:
        total = u.sum(-1); pitch = x[:, 2]
        return np.column_stack([x[:, 3:], -total*np.sin(pitch), total*np.cos(pitch)-9.81, .25*(u[:, 0]-u[:, 1])/.01])
    # DFKI published zero-friction/zero-motor-inertia double-pendulum model.
    m1, m2, l1, r1, r2 = .5593806151425046, .6043459469186889, .3, .3, .18377686083653508
    I1, I2, g = .053470810264216295, .02392374528789766, 9.81
    q1, q2, d1, d2 = x.T
    h = m2*l1*r2
    mass = np.empty((len(x), 2, 2))
    mass[:, 0, 0] = I1+I2+m2*l1*l1+2*h*np.cos(q2)
    mass[:, 0, 1] = mass[:, 1, 0] = I2+h*np.cos(q2)
    mass[:, 1, 1] = I2
    bias = np.column_stack([-2*h*np.sin(q2)*d1*d2-h*np.sin(q2)*d2*d2+g*(m1*r1*np.sin(q1)+m2*(l1*np.sin(q1)+r2*np.sin(q1+q2))), h*np.sin(q2)*d1*d1+g*m2*r2*np.sin(q1+q2)])
    tau = np.zeros_like(bias); tau[:, 0 if kind == 2 else 1] = u[:, 0]
    acc = np.linalg.solve(mass, (tau-bias)[..., None])[..., 0]
    return np.column_stack([x[:, 2:], acc])

def kind_of(label):
    if label.startswith('repo_cart'): return 0
    if label.startswith('repo_acrobot'): return 1
    if label.startswith('dfki_pendubot'): return 2
    if label.startswith('dfki_acrobot'): return 3
    if label == 'repo_towed_mass': return 4
    if label == 'mit_planar_quad_partial': return 5
    raise ValueError(label)

def rhs(x, u, kind):
    if kind in (2, 3, 5): return external_rhs(x, u, kind)
    x = np.atleast_2d(x); u = np.asarray(u).reshape(len(x), -1)
    if kind == 4:
        force = 4*(x[:, :2]-x[:, 2:4]) + .4*(x[:, 4:6]-x[:, 6:8])
        return np.column_stack([x[:, 4:], u-force, force])
    mass = np.empty((len(x), 2, 2)); bias = np.empty((len(x), 2))
    q1, q2, d1, d2 = x.T
    if kind == 0:
        mass[:, 0, 0] = 1.3
        mass[:, 0, 1] = mass[:, 1, 0] = .15*np.cos(q2)
        mass[:, 1, 1] = .075
        bias[:, 0] = -.15*np.sin(q2)*d2*d2
        bias[:, 1] = -.15*9.81*np.sin(q2)
        tau = np.column_stack([u[:, 0], np.zeros(len(x))])
    elif kind == 1:
        mass[:, 0, 0] = 5/3+np.cos(q2)
        mass[:, 0, 1] = mass[:, 1, 0] = 1/3+.5*np.cos(q2)
        mass[:, 1, 1] = 1/3
        bias[:, 0] = -np.sin(q2)*d1*d2-.5*np.sin(q2)*d2*d2+9.81*(1.5*np.sin(q1)+.5*np.sin(q1+q2))
        bias[:, 1] = .5*np.sin(q2)*d1*d1+.5*9.81*np.sin(q1+q2)
        tau = np.column_stack([np.zeros(len(x)), u[:, 0]])
    else:
        raise ValueError(kind)
    acceleration = np.linalg.solve(mass, (tau-bias)[..., None])[..., 0]
    return np.column_stack([x[:, 2:], acceleration])

def main():
    p = argparse.ArgumentParser(); p.add_argument('--parity', type=Path, required=True); p.add_argument('--traces', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(s) for s in a.parity.read_text().splitlines()]
    maximum = 0.; inverse = 0.; realization = 0.
    for row in rows:
        x=np.array(row['x'])[None]; u=np.array(row['u']).reshape(1,-1)
        f=rhs(x,u,row['kind'])[0]
        maximum=max(maximum,float(np.max(np.abs(f-row['dx']))))
        if row['kind']<4:
            inverse=max(inverse,abs(float(row['decoded_u'])-u[0,0]))
            actuated=0 if row['kind'] in (0,2) else 1
            output=1-actuated if row['local'] else actuated
            residual=1-output
            realization=max(realization,float(np.max(np.abs(np.array(row['r_rate'])-f[[residual,residual+2]]))))
    assert maximum<1e-10 and inverse<1e-10 and realization<1e-10, (maximum,inverse,realization)
    traces=[json.loads(s) for s in a.traces.read_text().splitlines()]
    replay=[]
    for label in sorted({r['model'] for r in traces}):
        group=[r for r in traces if r['model']==label]
        # Different horizons are grouped separately; no padding/changed holds.
        for n in sorted({len(r['commands']) for r in group}):
            batch=[r for r in group if len(r['commands'])==n]
            x=np.array([r['initial'] for r in batch]); u=np.array([r['commands'] for r in batch]); dt=batch[0]['dt']
            assert all(r['dt']==dt for r in batch)
            for j in range(n):
                step_u=u[:,j]; k1=rhs(x,step_u,kind_of(label));k2=rhs(x+dt/2*k1,step_u,kind_of(label));k3=rhs(x+dt/2*k2,step_u,kind_of(label));k4=rhs(x+dt*k3,step_u,kind_of(label));x+=dt/6*(k1+2*k2+2*k3+k4)
            cpp=np.array([r['final'] for r in batch]); goal=np.array([r['goal'] for r in batch])
            difference=float(np.max(np.abs(x-cpp))); error=float(np.max(np.linalg.norm(x-goal,axis=-1)))
            assert difference<2e-7, (label,difference)
            assert error<1e-3, (label,error)
            replay.append(dict(model=label,traces=len(batch),hold_steps=n,cpp_python_max_abs=difference,goal_error_max_l2=error))
    report=dict(equation_contexts=len(rows),rhs_max_abs=maximum,inverse_native_command_max_abs=inverse,normal_form_realization_max_abs=realization,independent_native_replays=replay,total_traces=len(traces),physical_goal_error_limit_l2=1e-3)
    a.out.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__':main()
