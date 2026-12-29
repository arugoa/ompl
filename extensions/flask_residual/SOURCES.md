# Mathematical and software provenance

- Original FLASK: Duong, Ramsey, Kingston, Thomason and Kavraki,
  *Ultrafast Sampling-based Kinodynamic Planning via Differential Flatness*,
  <https://arxiv.org/html/2603.16059v4>. The design comparison identifies the
  relevant equations and independently restates the connection algorithms.
- Author software: <https://github.com/KavrakiLab/ompl-flask>, pinned commit
  `da4e0583423de6836f08707d3087458f301c5c29`. Unmodified C++ source was built with
  VAMP and Python bindings disabled. The new integration calls its actual
  RRTConnect. Fixed-duration polynomial parity is checked against its
  `FixedDurationSteering`. No author source is copied into this package.
- Repository analytical models: `systems/cartpole.py`, `systems/acrobot.py`,
  `systems/towed_mass.py`, and the collocated/noncollocated decomposition in
  `systems/manipulator.py`. Their native force/torque units and default parameters
  are preserved. The formulas were independently implemented in C++ and checked
  against those Python models.
- Partial feedback linearization and planar-quadrotor equations: Russ Tedrake,
  *Underactuated Robotics*, Chapter 3,
  <https://underactuated.mit.edu/acrobot.html>. The quadrotor uses mass 1 kg,
  pitch inertia 0.01 kg m^2, rotor arm 0.25 m, gravity 9.81 m/s^2, and native
  rotor-force commands. The tested lower-order partial chart is `(z,pitch)`,
  with horizontal position and velocity retained as residuals.
- External double-pendulum model:
  <https://dfki-ric-underactuated-lab.github.io/double_pendulum/dynamics.html>.
  Published pendubot parameters:
  <https://dfki-ric-underactuated-lab.github.io/real_ai_gym_leaderboard/pendubot_simulation_robustness_leaderboard_v1.html>.
  The parameter set is reproduced below. Its alternative elbow-actuated case is
  explicitly a second actuator selection for the same mechanical plant, not a
  claim to reproduce a different leaderboard's parameter set.

| Parameter | Value |
| --- | ---: |
| m1 (kg) | 0.5593806151425046 |
| m2 (kg) | 0.6043459469186889 |
| l1 (m) | 0.3 |
| r1 (m) | 0.3 |
| r2 (m) | 0.18377686083653508 |
| I1 about joint (kg m^2) | 0.053470810264216295 |
| I2 about joint (kg m^2) | 0.02392374528789766 |
| g (m/s^2) | 9.81 |
| Motor inertia, damping, Coulomb friction | 0 |
| Native actuated-joint torque limit (N m) | 6 |

MuJoCo validation creates independent MJCF realizations of these ideal analytical
plants. Pivot inertias are converted to center-of-mass inertias with the
parallel-axis theorem. The engine requires a tiny positive body inertia. The default matched cart-pole
realization uses `I=1e-10`, `l=(0.075-I)/0.15`, `mp=0.15/l`, and `mc=1.3-mp`.
Consequently `mc+mp=1.3`, `mp*l=0.15`, and `mp*l*l+I=0.075`: every analytical
mass-matrix and gravity coefficient is preserved, despite the different internal
mass/inertia representation. Native commands and generalized coordinates remain
unchanged. The earlier uncorrected point-mass approximation is preserved as
`--cart-realization approximate`; its tiny mass-matrix discrepancy is separately
measured and must not be confused with integration error. Tendon springs
realize the two Cartesian spring/damper components of the towed-mass plant.
No state feedback or actuator-unit conversion is inserted during replay.

The example noncollocated charts use a 0.01 absolute coupling-denominator cutoff.
That is a declared regularity guard, not a physical parameter; it differs from
the repository charts' default 0.1 guard. New scores are not substituted for old
cohorts using different chart domains. State and command constraints in the
contribution are specified directly in `examples/models.hpp`.

Related work that limits the novelty claim:

- Ramasamy, Wu and Sreenath, *Dynamically Feasible Motion Planning through
  Partial Differential Flatness*, RSS 2014,
  <https://www.roboticsproceedings.org/rss10/p53.pdf>. Partial flatness and
  residual integration for planning predate this contribution. Their definition
  imposes a structured residual integrator chain with forcing from the output;
  this package accepts a supplied input-output normal form with general
  residual `g(eta,v,xi)` and an inverse that may depend on `xi`. The package does
  not claim to introduce partial flatness or establish a new global flatness
  classification. The prospective contribution is the FLASK connector and its
  affine/sampled-actuator implementation and qualification.
- Hagenmeyer and Zeitz, *Internal dynamics of flat nonlinear SISO systems with
  respect to a non-flat output*, Systems & Control Letters 52 (2004),
  <https://doi.org/10.1016/j.sysconle.2004.02.006>. Internal dynamics associated
  with a chosen output are established background, rather than a new concept
  introduced here.


## Self-contained OMPL fork packaging

The `systems/*.py` paths above identify the originating research repository,
not required files in this OMPL fork. Standalone reference equations are in
`tests/verify_models.py`, and independent engine realizations are in
`tests/verify_mujoco.py`. The optional actual-native cart adapter and its separate
model/license/provenance are documented in `native_tasks/README.md`.
The fork starts at official OMPL `ac1e5f33e1d7005f80f1ed015ecfe25400e58988`.
Historical qualification used the author revision named above; fresh fork-build
checks/replay receipts are explicitly separate under `evidence/`.
