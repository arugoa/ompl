"""Native MuJoCo replay of the EXACT sourced analytical plants, with no controller.

These are independent MJCF realizations of the analytical examples, not the
repository's separately parameterized dm_control/ManiSkill task benchmarks.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco

def xml_model(kind, cart_realization="matched"):
    common='<mujoco><compiler angle="radian"/><option timestep="0.000125" integrator="RK4" gravity="0 0 -9.81"/><default><joint damping="0" frictionloss="0" armature="0"/></default>'
    if kind == 0:
        body='''<worldbody><body><joint name="cart" type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/><body><joint name="pole" type="hinge" axis="0 1 0"/><inertial pos="0 0 .5" mass=".3" diaginertia="1e-10 1e-10 1e-10"/></body></body></worldbody><actuator><motor joint="cart" gear="1" ctrllimited="true" ctrlrange="-15 15"/></actuator>'''
        if cart_realization=="matched":
            # Preserve ALL analytical M/h coefficients despite the tiny body
            # inertia required by the engine: mp*l=.15, mp*l*l+I=.075,
            # mc+mp=1.3. No change to the analytical plant or command units.
            inertia=1e-10;length=(.075-inertia)/.15;mass=.15/length;cart=1.3-mass
            body=body.replace('mass="1"', f'mass="{cart:.17g}"', 1).replace('pos="0 0 .5" mass=".3"',f'pos="0 0 {length:.17g}" mass="{mass:.17g}"')
    elif kind in (1,2,3):
        external=kind!=1
        m1,m2,l1,r1,r2=(.5593806151425046,.6043459469186889,.3,.3,.18377686083653508) if external else (1,1,1,.5,.5)
        I1,I2=(.053470810264216295,.02392374528789766) if external else (1/3,1/3)
        j1=I1-m1*r1*r1;j2=I2-m2*r2*r2
        assert j1>0 and j2>0
        actuated='j1' if kind==2 else 'j2';bound=6 if external else 15
        body=f'''<worldbody><body><joint name="j1" type="hinge" axis="0 1 0"/><inertial pos="0 0 {-r1}" mass="{m1}" diaginertia="{j1} {j1} {j1}"/><body pos="0 0 {-l1}"><joint name="j2" type="hinge" axis="0 1 0"/><inertial pos="0 0 {-r2}" mass="{m2}" diaginertia="{j2} {j2} {j2}"/></body></body></worldbody><actuator><motor joint="{actuated}" gear="1" ctrllimited="true" ctrlrange="{-bound} {bound}"/></actuator>'''
    elif kind==4:
        body='''<worldbody><body><joint name="rx" type="slide" axis="1 0 0"/><joint name="ry" type="slide" axis="0 1 0"/><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/></body><body><joint name="lx" type="slide" axis="1 0 0"/><joint name="ly" type="slide" axis="0 1 0"/><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/></body></worldbody><tendon><fixed stiffness="4" damping=".4" springlength="0"><joint joint="rx" coef="1"/><joint joint="lx" coef="-1"/></fixed><fixed stiffness="4" damping=".4" springlength="0"><joint joint="ry" coef="1"/><joint joint="ly" coef="-1"/></fixed></tendon><actuator><motor joint="rx" gear="1" ctrllimited="true" ctrlrange="-10 10"/><motor joint="ry" gear="1" ctrllimited="true" ctrlrange="-10 10"/></actuator>'''
    elif kind==5:
        body='''<worldbody><body><joint name="x" type="slide" axis="1 0 0"/><joint name="z" type="slide" axis="0 0 1"/><joint name="pitch" type="hinge" axis="0 -1 0"/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/><site name="rotor1" pos=".25 0 0"/><site name="rotor2" pos="-.25 0 0"/></body></worldbody><actuator><general site="rotor1" gear="0 0 1 0 0 0" ctrllimited="true" ctrlrange="0 15"/><general site="rotor2" gear="0 0 1 0 0 0" ctrllimited="true" ctrlrange="0 15"/></actuator>'''
    else:raise ValueError(kind)
    return common+body+'</mujoco>'

def kind_of(label):
    if label.startswith('repo_cart'):return 0
    if label.startswith('repo_acrobot'):return 1
    if label.startswith('dfki_pendubot'):return 2
    if label.startswith('dfki_acrobot'):return 3
    if label=='repo_towed_mass':return 4
    if label=='mit_planar_quad_partial':return 5
    raise ValueError(label)

def state_valid(x, label, cohort):
    if not np.isfinite(x).all():return False
    kind=kind_of(label)
    if kind<4:
        if np.max(np.abs(x[:2]))>20 or np.max(np.abs(x[2:]))>40:return False
        if kind==0 and abs(x[0])>2:return False
        if label.endswith('_noncollocated'):
            coupling=.15*np.cos(x[1]) if kind==0 else (1/3+.5*np.cos(x[1])) if kind==1 else .02392374528789766+.6043459469186889*.3*.18377686083653508*np.cos(x[1])
            if abs(coupling)<.01:return False
        if cohort=='hard_saved_paths' and np.any(np.abs(x)>np.array([.25,.2,.5,.5])):return False
        return True
    if kind==4:return np.max(np.abs(x))<10
    return abs(x[2])<1.2 and np.max(np.abs(x))<5

def main():
    p=argparse.ArgumentParser();p.add_argument('--parity',type=Path,required=True);p.add_argument('--traces',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cart-realization',choices=['matched','approximate'],default='matched');a=p.parse_args()
    models={k:mujoco.MjModel.from_xml_string(xml_model(k,a.cart_realization)) for k in range(6)}
    for k in models:(a.out.parent/f'analytical_{a.cart_realization}_plant_{k}.xml').write_text(xml_model(k,a.cart_realization))
    max_rhs=0.
    equation_rows=[json.loads(s) for s in a.parity.read_text().splitlines()]
    for row in equation_rows:
        m=models[row['kind']];d=mujoco.MjData(m);x=np.array(row['x']);n=m.nq;d.qpos[:]=x[:n];d.qvel[:]=x[n:];d.ctrl[:]=np.array(row['u']).reshape(-1);mujoco.mj_forward(m,d)
        max_rhs=max(max_rhs,float(np.max(np.abs(np.r_[d.qvel,d.qacc]-row['dx']))))
    equation_pass=max_rhs<2e-6
    results=[]
    for row in [json.loads(s) for s in a.traces.read_text().splitlines()]:
        m=models[kind_of(row['model'])];d=mujoco.MjData(m);x=np.array(row['initial']);n=m.nq;d.qpos[:]=x[:n];d.qvel[:]=x[n:];mujoco.mj_forward(m,d)
        # One native step duration is configured to reproduce the declared hold
        # period exactly; each hold uses four native RK4 substeps.
        m.opt.timestep=row['dt']/4
        low,high=m.actuator_ctrlrange.T
        commands=np.array(row['commands']);assert np.all(commands>=low) and np.all(commands<=high)
        trajectory_pass=state_valid(x,row['model'],row['cohort'])
        for command in commands:
            d.ctrl[:]=command
            for sub in range(4):
                mujoco.mj_step(m,d)
                trajectory_pass=trajectory_pass and state_valid(np.r_[d.qpos,d.qvel],row['model'],row['cohort'])
        final=np.r_[d.qpos,d.qvel]; difference=float(np.max(np.abs(final-row['final'])));error=float(np.linalg.norm(final-row['goal']))
        agreement_pass=difference<3e-6;goal_pass=error<1e-3
        results.append(dict(model=row['model'],cohort=row['cohort'],case=row['case'],command_holds=len(commands),hold_seconds=row['dt'],cpp_mujoco_max_abs=difference,physical_goal_error_l2=error,cpp_agreement_pass=agreement_pass,native_goal_pass=goal_pass,sampled_trajectory_pass=bool(trajectory_pass)))
    report=dict(engine='MuJoCo',version=mujoco.__version__,equation_contexts=len(equation_rows),rhs_max_abs=max_rhs,trace_count=len(results),physical_successes=sum(r['native_goal_pass'] for r in results),agreement_successes=sum(r['cpp_agreement_pass'] for r in results),cart_realization=a.cart_realization,goal_tolerance_l2=1e-3,controller='none; replay unchanged native force/torque commands',scope='independent realizations of analytical plants; not dm_control or ManiSkill task cohorts',traces=results)
    a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='traces'},indent=2))
    assert equation_pass and all(r['cpp_agreement_pass'] and r['native_goal_pass'] and r['sampled_trajectory_pass'] for r in results), 'Native validation failed; full failures are preserved in the output receipt'
if __name__=='__main__':main()
