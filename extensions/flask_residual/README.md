> **OMPL fork integration (December29):** Start at [the reviewer guide](../../RESIDUAL_FLASK.md).
> The compiled connector sources match the sealed v2 contribution. Root OMPL enables
> the package with `-DOMPL_BUILD_FLASK_RESIDUAL=ON`; it is OFF by default.
> The optional `native_tasks/` example and `evidence/` additionally record the actual
> DMControl cart port (100/100 fresh plans and independent native executions).
> That port is distinct from the local analytical examples summarized below.

# Analytical residual steering for FLASK — review candidate

The [rendered design review](paper/design_comparison.pdf) and [LaTeX source](paper/design_comparison.tex)
compare the original paper and this extension side by side. The first page
explains the difference in plain language; later pages give equations,
pseudocode, proofs with explicit assumptions, historical failures, and updated
qualification results.

This optional C++17 package leaves the author FLASK source and shared
training/planning experiments unchanged. It adds a continuous residual connector,
a continuous exact-affine specialization, and an explicitly different optional
planning stage for physical actuators that hold each command for a finite time.

## Completed qualification

The machine-readable [current summary](paper/summary.json) records **1994/2000
matched and 1992/2000 fresh accepted local connections**, all passing full held-
actuator native replay. All 1983 v1 returns are retained on identical endpoints.
The worst full-state native endpoint error across the 4000-query suite is
1.46e-8; the 14 unreturned connections are explicit bounded-solver rejections,
not task-success scores. Every one of the ten saved hard RRT paths now passes,
with worst C++ native error below 3.9e-8 at unchanged 0.5ms command holds.

Independent Python and MuJoCo replay 90 selected unchanged-command traces,
including sampled physical trajectory constraints in MuJoCo. One shared set
of 1000 RHS contexts validates the analytical equations. Final selected traces
are byte-identical before/after the final numerical-range guards. CTest 8/8 and
the connector/full-held-endpoint ASan/UBSan regressions pass.

Connector time and complete held-actuator end-refinement time are separate:
the latter costs milliseconds. The exact-affine comparison uses 1000 identical
queries with interleaved RK4/exact timing and three repetitions per case;
see the summary/report for medians, tails, paired speedup and cold cache costs.
The historical v1 metrics and failures remain separately labelled.

## Three explicit contracts

| Mode | State/command model | What success establishes |
| --- | --- | --- |
| Continuous normal form | `eta_dot=A eta+B v`, `xi_dot=g(eta,v,xi)`, `x=K(eta,xi)`, `u=Omega(eta,v,xi)` | Output boundary jets and numerical residual endpoint/grid/decoded constraints pass. |
| Exact continuous affine | Jointly affine `g=F xi+E eta+H v+b`; augmented matrix-exponential flow | Continuous residual endpoint closes without residual time-step truncation; fixed-time finite-basis minimum output effort, subject to stated feasibility assumptions. |
| Held-actuator analytical planning | Full analytical physical dynamics under actual command holds; inverse evaluated at the predicted held midpoint | The complete physical goal and sampled physical trajectory/input constraints pass independent finer-grid replay. This is a numerical qualification, not a proof for an uncertain real plant. |

`Motion::success()` is a continuous-chart result. It is **not** an execution
certificate for command holds. `SampledRefinement::success` additionally requires
the declared native replay checks. The two contracts must not be silently mixed.
The affine continuous minimum-effort certificate does not automatically apply
after the held-actuator accuracy stage changes its endpoint problem.

A model supplies its analytical normal form and regular domain; this package does
not discover one from an arbitrary simulator. Tested examples preserve every
native actuator, its physical force/torque units, and its actual bounds. No
tracking/LQR/PD controller, policy, residual actuator, state lookup, measured-state
feedback, action rescaling, or post-hoc command repair is introduced.

## What the solver does

`Connector<Model,L>` retains the original fixed-time Hermite/FLASK output seed.
It adds degree-`2*q+L-1` output polynomials whose first `q` endpoint jets vanish.
The default integrated-Legendre basis diagonalizes the actual output-effort
metric. `Basis::BoundaryBumps` retains the original contribution's basis for
explicit comparison. This is a basis change, not data standardization.

The residual endpoint Jacobian is propagated through the declared Euler or RK4
transition using fixed-size forward derivatives. Rank-aware, bounded,
backtracked steps minimize linearized output effort. Jointly affine numerical
maps use a cached weighted inverse. Optional `polish()` retains only valid,
feasible motions with lower output effort; `stationarity()` reports a numerical
**equality** KKT residual, not active-constraint or global optimality.

If the nonlinear minimum-effort iteration stalls, the default bounded
`feasibility_fallback` tries the original coefficient-norm solver and bump basis.
It uses the same dynamics, endpoints and validity checks, then converts its
coefficients back to the current basis. `solver_phases`, update/rollout counters,
and wall time include this extra attempt. Result counters describe the selected
duration; the outer connection wall time includes every attempted duration. It is a feasibility fallback, not an
optimality certificate; disable it for the single-phase ablation.

`AffineConnector<Model,L>` is a separate optional type. It infers the constant
coefficients from zero/unit probes of the declared affine-rate formula (which
must support that affine extension; physical validity is checked separately), augments them with polynomial
derivative chains and a constant coordinate, and caches matrix-exponential flow
maps. Runtime residual samples can be evaluated independently. Its weighted
minimum is global over the chosen fixed-time polynomial family in exact
arithmetic. For the continuous affine problem, the nested Legendre family also has monotone
minimum-cost convergence to the unrestricted fixed-time optimum under the
explicit density/endpoint-authority assumptions proved in the report. The code
exposes `L`; it does not automatically grow it. Floating-point matrix-exponential
error and conditioning remain. This does not prove
a global optimum over all curves, durations, obstacle routes, or native energy.

## Physical command holds: accuracy refinement

`sampled_decode.hpp` is an **offline analytical planning stage**. For each hold,
it computes the exact interval mean of the virtual acceleration, solves a bounded
implicit midpoint native inverse using the predicted held physical state, and
propagates that state under the held native command. No executed observation is
read; nothing adjusts commands during execution.

The optional end refinement caches the unchanged prefix. It anchors the final
curve's source jet to the actual predicted carried state, then optimizes its
terminal reference jet and boundary-null output coefficients against the **full
physical endpoint**. The terminal reference calibration is explicitly recorded
as `reference_terminal_shift`; the carried source adjustment is
`reference_source_shift`. These reference jets are virtual-input parameters in
this mode, rather than claims of exact continuous output tracking by a held
actuator. The physical goal is fixed.

Every command still comes directly from the analytical native inverse. Temporary
query-domain violations can occur in optimization trials, but only a final path
passing the complete finer-grid physical input/chart/state/domain/goal checks can
be returned. Model input/chart checks are retained in trial decoding. Final
commands are replayed unchanged with four RK4 substeps per hold; independent
Python and MuJoCo scripts check the same command files.

```cpp
Options chart_options;
chart_options.integration = Integration::AnalyticalRK4;
chart_options.verify_grid = true;
Connector<MyModel> connector(model, duration, chart_options);
auto motion = connector.connect(eta_start, xi_start, eta_goal, xi_goal);
if (!motion.success()) { /* reject this connection */ }

// Optional complete physical qualification/refinement, uniform order-two chains.
SampledRefinementOptions physical_options;
physical_options.decode.hold_seconds = native_dt;
auto qualified = refine_sampled(model, std::vector{motion.curve},
    physical_start, physical_goal, physical_options, physical_constraint_check);
if (!qualified.success) { /* reject; do not execute a partial/failed plan */ }
// The executor receives qualified.plan.holds unchanged.
```

The `residual_tolerance` option name is retained for compatibility but now applies
to the complete physical endpoint Newton residual in this stage.
`physical_tolerance` separately gates independent native replay.
A failed solve or grid check does not prove physical unreachability. Configured
durations are tried in order; the first valid connection is returned. The
adapter does not minimize cost over durations.

## Model interface and cache identity

See [examples/models.hpp](examples/models.hpp) for complete implementations.
`Outputs`, `Order`, `Residuals`, `Inputs` and the `Affine` declaration are compile-
time constants. The continuous connector requires:

- `rate<Scalar>(eta, v, xi)`, accepting both double and fixed-size Eigen forward
  derivatives; chart singularities can raise `std::domain_error`.
- `state_valid(eta, xi)` for state/chart/scene constraints and
  `valid(eta, v, xi)` additionally checking the decoded native command.
- An optional `valid_motion(curve, residual_samples)` batch callback, which must
  enforce the same constraints as scalar validation, including finite values.

The held-actuator stage additionally requires `encode(x, eta, xi)`,
`join(eta, xi)`, `control(eta, v, xi)`, `dynamics(x, u)` and `input_valid(u)`.
For one native input, the example control/dynamics API uses a scalar; for
multiple inputs it uses an `Inputs`-vector. This is only a type convention and
never changes actuator quantity or units. The complete physical state has
`Outputs*Order + Residuals` coordinates in this normal-form contract.

The optional constructor units vector applies positive physical residual scales
(default ones); it is not a learned normalizer and never transforms a command.
A connector owns mutable work buffers: use one per planning thread. Returned
motions own their data. The model parameters, scene and bounds must remain fixed
for a cache/query; rebuild when their identities change.

## OMPL integration and constraints

The adapter calls **unmodified author OMPL RRTConnect** from commit
`da4e0583423de6836f08707d3087458f301c5c29` of
<https://github.com/KavrakiLab/ompl-flask>. It uses complete directed edges,
disables intermediate insertion, validates both tree directions by forward
shooting, and carries residuals across the whole extracted path without resets.
Domain bounds are checked along motions as well as at nodes. Cached edges are
reused only when the carried source and grid are identical; otherwise refinement
warm-starts a reconnection. Higher analytical RK4 grids are bounded explicitly.

`RRTConnect<Model>` uses the ordinary continuous connector. The optional exact
affine steering is selected with
`RRTConnect<Model,L,AffineConnector<Model,L>>`. Both integrations are tested
against the actual author C++ library. Finite-range residual interpolation,
intermediate-state insertion, and compatibility with every OMPL planner are not
claimed. No outer optimal planner or rewiring method is silently substituted.

`refinement_seconds`/`refinement_us` measure a complete separately timed end
refinement phase, not accumulated execution reconnection time. Initial search,
end refinement, command preparation, and physical execution are distinct.
If reporting execution reconnections elsewhere, use the median time of one call.

## Build, tests, and reproduction

Dependencies: C++17, CMake >=3.18, Eigen >=3.3 including its MatrixFunctions header.
No Python, PyTorch, GPU, or external optimization library is required at runtime.

```bash
cmake -S extensions/flask_residual -B /tmp/flask-residual-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/flask-residual-build -j 1
ctest --test-dir /tmp/flask-residual-build --output-on-failure
```

For actual author OMPL, build the pinned dependency with VAMP/Python bindings
disabled, then add these CMake options:

```bash
-DFLASK_RESIDUAL_OMPL=ON \
-DFLASK_OMPL_SOURCE=/absolute/path/to/ompl-flask \
-DFLASK_OMPL_BUILD=/absolute/path/to/ompl-build
```

A complete reproducible run uses a new evidence directory:

```bash
extensions/flask_residual/scripts/reproduce.sh /tmp/flask-residual-evidence 100
```

Set `FLASK_OMPL_SOURCE` and `FLASK_OMPL_BUILD` to include author OMPL tests.
Set `FR_VALIDATE_PYTHON=1` and `FR_PYTHON` for independent Python/MuJoCo checks;
The portable Python equation checks need NumPy; independent engine replay
additionally needs MuJoCo. Neither requires the original learning repository. Set `FR_HARD_PATHS` to the bundled ten-path evidence file for all hard
paths; otherwise the worst-case regression fixture is used.

The local cohort contains 100 constructed attainable and 100 independently
sampled full-state queries per chart across ten analytical chart variants.
Constructed goals are generated with the **v1** basis so paired query endpoints
remain identical. Duration candidates are 0.6/1.2/2.4 seconds, grids 64/128/256,
and per-phase update budgets 6/16/16. All attempted durations/phases count in
connection time. A second seed, 20261229, gives a fresh 2000-query cohort.
`benchmark_residual 100 traces.jsonl multi sampled [SEED]` enables complete
held-actuator qualification. `benchmark_affine` compares identical affine
queries; `benchmark_sampled SAVED_PATHS traces.jsonl` replays the saved hard paths.

Eight focused CTest targets (seven without optional OMPL) cover output boundaries, analytic sensitivities,
Euler compatibility, failed-grid rejection, finite/singular inputs, batch
validity, an explicit fallback regression, affine quadratic optimality, nonlinear
equality stationarity, conditional error bounds, exact affine flow versus an
independent closed-form solution, actual OMPL integration, and held-actuator
full-state accuracy/unreachable-target rejection.

## Mathematical and measured scope

For smooth regular continuous normal forms, output boundary preservation is
algebraic. The affine fixed-time finite-basis effort minimum has a direct proof.
Local residual endpoint authority follows from a full-row-rank endpoint Jacobian;
this does not imply global reachability or finite-budget convergence. The
conservative formulas in `bounds.hpp` become mathematical accuracy/clearance
bounds only when the caller supplies valid uniform constants and a containing
error-tube domain. Sampled maxima are not certified constants.

The current nonlinear connector does not certify second-order sufficiency,
global nonlinear optimality, constraint-active KKT conditions, probabilistic
completeness, or asymptotic optimality. Those require additional hypotheses and
algorithms; increasing the RRTConnect sample count alone is insufficient.
The finite polynomial family, fixed duration list and bounded solver remain
explicit restrictions. Fully flat models can keep the existing author FLASK
implementation directly.

Current numerical tests use uniform order-two native chains, up to two outputs
and four residual coordinates. Algebraic regression tests additionally cover
orders one and four. Mixed orders, automatic chart switching, contact/hybrid
resets, high-DOF VAMP performance and robustness to arbitrary model uncertainty
are not established. Angular coordinates are local analytical chart coordinates;
trigonometric physical decoding is exact. No global angular chart is claimed.

The independent MJCFs reproduce the analytical plants, **not** the differently
parameterized dm_control or ManiSkill task cohorts. For the cart, the default
matched realization compensates the engine's tiny positive body inertia while
preserving every analytical mass/bias coefficient. The earlier uncompensated
approximation remains an explicit comparison (`--cart-realization approximate`).
Raw failures are retained. See [SOURCES.md](SOURCES.md) for parameters and primary
sources, and [SUBMISSION.md](SUBMISSION.md) for the submission claim and limits.

This work does not introduce partial differential flatness: that predates FLASK.
The potential contribution is the optional FLASK connector/affine fast path,
explicitly qualified held-actuator planning, and reproducible mathematical,
accuracy and timing evidence. No universal optimality, universal microsecond
runtime, or publication acceptance is promised.

### Optional tolerance-aware refinement profile

An additional configuration test sets the internal endpoint iteration tolerance
to `0.001/(2*sqrt(NX))`, retaining the same final full-physical acceptance
tolerance (0.001), bounds and finer replay grid. It returns the same 1994/2000
and 1992/2000 local connections, with worst errors 7.91e-5 and 9.45e-5.
Single-run median end-refinement times are 1.47 and 1.45 ms, versus 13.20 and
13.22 ms for strict default iteration stopping. The ten saved hard paths still
all pass (worst 2.31e-4), but their median remains 16.63 ms. These are additional
configurations on the same queries, not independent cases or a universal speedup.
Default source tolerances remain unchanged; driver patches and profile receipts
are preserved with the release evidence.
