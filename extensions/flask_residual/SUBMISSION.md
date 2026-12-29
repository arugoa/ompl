# Proposed contribution for FLASK maintainers

This package extends the FLASK connection/validation architecture to supplied
analytical input-output normal forms with residual dynamics. It preserves the
fully flat author implementation and uses one unmodified author OMPL RRTConnect
for its integration tests. No change to shared learned models is part of this
submission candidate.

The proposed technical contribution has three parts:

1. A compiled, bounded residual endpoint solver with endpoint-null output
   coordinates, fixed-size sensitivities, explicit rank/validity handling,
   complete carried residuals, and an optional legacy-root feasibility fallback.
2. An exact continuous affine residual specialization with cached
   matrix-exponential polynomial forcing, independently evaluable residual
   samples, and a proved fixed-time finite-basis minimum output-effort solution.
3. Explicit analytical planning for held native actuators, including complete
   physical endpoint refinement and independent replay. This repairs a measured
   failure of continuous-reference midpoint command export without adding an
   execution tracker, hidden actuator, or action-repair wrapper.

The [design document](paper/design_comparison.pdf) gives a plain-language page,
side-by-side paper/new mathematics and algorithms, and proofs with assumptions.
The [README](README.md) defines the distinct continuous and held-actuator
contracts and reproduction commands. Machine-readable release summaries and
receipts accompany the source; raw failures are retained alongside successes.

Completed qualification: 1994/2000 matched and 1992/2000 fresh local connections
are returned; every return passes complete physical held-input replay, and all
1983 v1 successes are retained. Worst suite endpoint error is 1.46e-8. All ten
saved hard RRT paths pass at unchanged 0.5 ms command holds (worst 3.88e-8).
Independent Python/MuJoCo validate 90 selected traces, with sampled physical
bounds checked in MuJoCo. All 8 CTests and the connector/held-endpoint sanitizer
regressions pass. On 1000 identical affine queries, the exact continuous solver
has 17.4 µs warm median versus 45.2 µs for RK4, with 2.60× median paired speedup;
its larger cold setup cost is reported. General end refinement takes
milliseconds. These are local analytical-plant tests, not task-success or
hardware-robustness scores.

The defensible claim is **an optional analytical residual connector and qualified
actuator-held planning implementation**, not a new definition of partial
flatness, universal feasibility, finite-time global optimality, or uniform
microsecond latency. Ramasamy, Wu and Sreenath (RSS 2014) and other internal-
dynamics planning work must be cited. The nonlinear solver's stationarity check
is an equality-constrained numerical diagnostic, not a general global optimum
certificate. The affine optimum is over a fixed polynomial family/duration.

Measured local connection time, cold setup, actual search, end-refinement wall
time and physical replay are reported separately. An accurate nonlinear held-
actuator refinement can cost milliseconds; that cost must not be hidden behind
microsecond connection figures. No speed ratio against the paper's different
UR5/VAMP benchmark is asserted.

The qualification is deliberately limited to the supplied smooth analytical
models, bounded local query distributions, sampled validity and declared
native command periods. It does not establish high-DOF cluttered VAMP
performance, contact/hybrid mode transitions, robustness to arbitrary model
error, or global completeness/asymptotic optimality of the current first-solution
RRTConnect adapter. A broader paper claim would need those additional
experiments and, where relevant, additional theory.

This is prepared for maintainer/research review. It has not been submitted,
published, merged, or attributed to the FLASK authors.
