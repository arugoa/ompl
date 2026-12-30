# Steering with residual dynamics {#residualPlanning}

A partially flat analytical model can retain output-derivative coordinates and
additional residual coordinates:

\f[
\dot\eta=A\eta+Bv,\qquad \dot r=g(\eta,v,r).
\f]

`ompl::base::residual::Steering` constructs a fixed-duration output polynomial
between prescribed endpoint jets. It adjusts endpoint-null polynomial
coefficients so that forward propagation of the residual reaches its endpoint.
The residual has no independent input. The implementation requires the model's
normal form; it does not discover one from a simulator.

For each output, the correction has the form

\f[
y_c(t)=y_H(t)+\sum_{\ell=0}^{L-1}c_\ell b_\ell(t),\qquad
b_\ell^{(j)}(0)=b_\ell^{(j)}(T)=0\quad(0\leq j<q).
\f]

Thus every trial retains the Hermite seed's endpoint jets. The local solve
adjusts the interior coefficients to close the additional endpoint equation
\f$r(T;c)-r_{\mathrm{goal}}=0\f$, integrating from the prescribed initial
residual on every trial.

The original `FlatStateSpace` and its fully flat steering are unchanged.
The residual implementation is header-only so that fixed-size Eigen derivatives
and model callbacks can be inlined. Its public headers are installed with the
other flat-planning headers.

## Model interface

A model supplies the compile-time constants `OUTPUT_DIMENSION`, `OUTPUT_ORDER`,
`RESIDUAL_DIMENSION` and `IS_AFFINE`. For a uniform derivative order \f$q\f$,
`eta` is an output-dimension by \f$q\f$ matrix, `v` has one entry per output,
and `r` has `RESIDUAL_DIMENSION` entries. The callback

```cpp
template <class Scalar>
ResidualVector<Scalar> rate(const OutputJets<Scalar> &eta,
                            const VirtualInput<Scalar> &v,
                            const ResidualVector<Scalar> &r) const;
```

must accept both `double` and Eigen forward-differentiation scalars. The names
above denote the appropriate fixed-size Eigen matrix types; they are not
additional library classes. `isValid(eta, v, r)` checks the chart and any decoded
input constraints. `isStateValid(eta, r)` additionally supports the state-space
adapter. An optional `isMotionValid(curve, residualSamples)` replaces pointwise
model validation and must enforce the same constraints, including finite values.
All const model callbacks must be safe for concurrent read access. Invalid
analytical chart evaluations may throw `std::domain_error`.

`SteeringOptions` bounds the local iterations and backtracking. Euler and RK4
use explicitly configured residual grids; `verifyGrid` additionally checks a
finer grid with the same model and endpoints. Positive residual units supplied
to the steering constructor scale numerical endpoint errors only. They do not
change the model, endpoint coordinates or decoded controls.

A solver owns reusable mutable shooting workspaces. Use one solver per planning
thread. Returned motions own their polynomials, residual samples and diagnostics.
Changing model parameters or the scene requires rebuilding affected solver
instances; a failed local connection is not a proof of unreachability.

## Exact affine specialization

For a model declaring the jointly affine rate

\f[
g(\eta,v,r)=Fr+E\eta+Hv+b,
\f]

`AffineSteering` caches the augmented matrix-exponential flow. The rate must be
defined on the zero/unit probes used to recover its affine coefficients;
trajectory feasibility is checked separately. Subject to endpoint consistency,
its weighted inverse minimizes output-derivative effort over the chosen
fixed-time polynomial family. This is not an optimum over durations, obstacle
routes or physical actuator effort. Floating-point conditioning and numerical
validity sampling remain.

## Use with ordinary OMPL planners

`ResidualStateSpace<Model>` packs output-major jet coordinates followed by the
residual into an ordinary real-vector space. Applications supply bounds and the
usual state validity checker. `ResidualMotionValidator<Space>` checks directed
connections and also applies the installed OMPL checker along the validation
grids, allowing ordinary collision predicates without embedding a robot or scene
in the library.

Use complete-edge extensions with `RRTConnect` and disable intermediate-state
insertion. Its range does not define a straight-line residual interpolation.
Fractional interpolation follows a forward-connected output curve and propagates
the residual; it can fail when that connection is unavailable. This adapter does
not assert compatibility with every geometric planner.

The adapter caches fixed-duration shooting workspaces and serializes their use
in const state-space operations. It does not install a sampler, own a planner,
choose a task goal, or impose a search deadline. Planner termination and repeated
`solve` calls remain normal OMPL application choices.

After extracting a path, call `validatePath` with its states and the same state
validity callback. This reconnects each edge from the preceding edge's actual
propagated residual and checks the complete finer-grid rollout when enabled.
An intermediate residual is never reset to a nominal node. A rejected path
returns no qualified motion sequence; the application can continue its existing
search. A list of locally accepted tree edges alone is not a global residual
closure certificate.

See `demos/flat/ResidualPlanning.cpp` for a dimensionless normal form using the
ordinary `RRTConnect` class. The focused regressions are under `tests/base/flat/`.
Build them through `OMPL_BUILD_TESTS`; the demo uses `OMPL_BUILD_DEMOS`. No extra
root build option, simulator, Python dependency or task dataset is required.

With the normal OMPL build dependencies installed:

```sh
cmake -S . -B build -DOMPL_BUILD_TESTS=ON -DOMPL_BUILD_DEMOS=ON
cmake --build build --target test_residual_steering test_residual_affine \
  test_residual_control test_residual_state_space demo_ResidualPlanning
ctest --test-dir build --output-on-failure -R '^test_residual_'
./build/demos/demo_ResidualPlanning
```

The existing `test_flat_*` targets provide the unchanged fully flat regressions.

## Held-command endpoint qualification

`ResidualControl.h` provides a separate, optional analytical planning stage for
uniform second-order output chains. Its model additionally supplies
`INPUT_DIMENSION`, `encode`, `control`, `dynamics` and `isControlValid`. A single
input uses a scalar dynamics/control callback; multiple inputs use fixed-size
vectors. The full physical dimension is output dimension times output order
plus residual dimension. The synthetic regression model demonstrates this API.

The caller must explicitly supply a maximum command interval in
`HeldControlOptions::holdSeconds`. A curve of duration T uses equal holds of
duration T / ceil(T / holdSeconds). Applications requiring an exact native clock
must constrain durations accordingly or use their own native-clock adapter.
The implementation predicts held commands
using the supplied analytical physical dynamics and can refine output parameters
against the complete physical endpoint. It never reads executed observations,
adds a residual actuator, clips controls, or installs a feedback controller.
All edges before the final edge are retained unchanged during refinement.

This stage uses continuous physical equations with RK4 and finer-grid
qualification. It must not be substituted for a different simulator-specific
fixed-step map. Such native-clock adapters and task execution harnesses belong
to the application. A qualified analytical held-command plan is not by itself a
native simulator or hardware execution-success measurement.

## Limits and related work

The polynomial implementation currently accepts uniform derivative orders one
through eight. High orders and extreme durations can still be ill-conditioned.

Nonlinear endpoint correction is a bounded local solve. Rank loss, an inadequate
polynomial family and active validity constraints can reject feasible problems.
No global optimality, asymptotic optimality or probabilistic completeness of the
resulting search is established here. Validation is sampled; between-sample
bounds in `ResidualBounds.h` are conditional on supplied uniform constants valid
on the complete trajectory/error tube. Sampled maxima alone do not certify them.

Partial flatness and residual integration predate this extension. Relevant
background includes [Ramasamy, Wu and Sreenath (RSS2014)](https://www.roboticsproceedings.org/rss10/p53.pdf).
The connection structure extends [FLASK](https://arxiv.org/abs/2603.16059);
this code does not introduce a new definition of partial flatness.
