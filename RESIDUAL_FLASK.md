# Analytical residual FLASK: research review fork

This fork adds an optional residual connector to the **official OMPL codebase**,
which already contains FLASK. Existing OMPL/FLASK behavior remains unchanged by
default. The contribution is under [`extensions/flask_residual/`](extensions/flask_residual/).
No policy, tracking controller, extra actuator or learned model is included.

Start with the [rendered mathematical design review](extensions/flask_residual/paper/design_comparison.pdf)
([LaTeX](extensions/flask_residual/paper/design_comparison.tex)). Page one explains
the change in ordinary language. The remaining pages compare the original paper
and new equations/pseudocode side by side and state the assumptions and limits.
The later native-clock integration is documented separately below; historical
results in the sealed PDF are not relabeled as new-OMPL measurements.

## What changes

For a supplied analytical normal form,

$$
\dot\eta=A\eta+Bv,\qquad \dot r=g(\eta,v,r),\qquad
x=K(\eta,r),\quad u=\Omega(\eta,v,r),
$$

the original FLASK polynomial remains the output seed. Endpoint-null polynomial
corrections change its interior while preserving all required endpoint jets.
Their coefficients are solved so forward-integrated residuals reach the full
residual goal. Residuals are never independently actuated or reset at tree nodes.
An exact-affine specialization caches matrix-exponential flow and provides a
fixed-time finite-family minimum-output-effort solution under stated assumptions.

Continuous chart closure is distinct from physical execution with held commands.
The optional held-actuator stage checks/refines the complete physical endpoint.
For the native cart example, an analytical native-clock model qualifies every
candidate edge before tree admission and carries the physical state through the
whole extracted path. Search continues in the same tree after a rejected path.
Controls are decoded offline and executed unchanged at the original interval.
See [`native_tasks/README.md`](extensions/flask_residual/native_tasks/README.md).

## Build and run tests

C++17, CMake, Eigen3 and normal OMPL dependencies are required. On Ubuntu:

```bash
sudo apt-get install cmake g++ libeigen3-dev libboost-serialization-dev libboost-program-options-dev
cmake -S . -B build/residual -DCMAKE_BUILD_TYPE=Release \
  -DOMPL_BUILD_FLASK_RESIDUAL=ON -DOMPL_BUILD_VAMP=OFF \
  -DOMPL_BUILD_PYTHON_BINDINGS=OFF -DOMPL_BUILD_DEMOS=OFF -DOMPL_BUILD_TESTS=OFF
cmake --build build/residual -j 2
ctest --test-dir build/residual --output-on-failure
```

`OMPL_BUILD_TESTS=OFF` disables the upstream test suite only; the opt-in extension
still registers its own eight CTests. Disable `OMPL_BUILD_FLASK_RESIDUAL` to build
ordinary OMPL. VAMP is disabled in these qualification commands; its performance
and ABI combination have not been qualified by this contribution.

An Eigen-only build of the standalone connector is also available:

```bash
cmake -S extensions/flask_residual -B build/residual-core -DCMAKE_BUILD_TYPE=Release
cmake --build build/residual-core -j 2
ctest --test-dir build/residual-core --output-on-failure
```

## Planning success and execution success

**Fresh fork qualification:** clean Release build and8/8 CTests pass. A newly
planned repeat of native cart case0 passes independent MuJoCo replay at2.02e-9
raw endpoint L2 and produces the exact historical command sequence. All100
archived native-cart command sequences also pass a fresh self-contained replay.
The full100 planning searches were not rerun on the new OMPL revision.


These historical qualification cohorts used the pinned author OMPL build
`da4e0583423de6836f08707d3087458f301c5c29`. This fork starts from official OMPL
`ac1e5f33e1d7005f80f1ed015ecfe25400e58988`. A fresh fork-build test receipt is
stored separately in `evidence/fork_validation.json`; it must not be read as a
rerun of every historical search on the newer OMPL revision.

| Planner / cohort | Planning / local connection success | Physical execution success | Independent engine replay |
| --- | ---: | ---: | --- |
| Ordinary fully flat FLASK: analytical car, existing task cohort | 100/100 | 100/100 | Task-native engine evaluation |
| Ordinary fully flat FLASK: analytical drone, existing task cohort | 100/100 | 100/100 | Task-native engine evaluation |
| Ten analytical variants, matched local queries | 1994/2000 | 1994/2000 full held-input plant replays | MuJoCo: 40/40 selected returned traces |
| Ten analytical variants, fresh local queries | 1992/2000 | 1992/2000 full held-input plant replays | MuJoCo: 40/40 selected returned traces |
| Saved hard cart RRT paths | 10/10 saved paths qualified | 10/10 at original 0.5 ms holds | MuJoCo: 10/10 |
| Towed mass with obstacle | 20/20 | 20/20 plant replays | Separate engine replay not measured |
| Local-cart OMPL timing cohort | 100/100 | Not measured | Not inferred from valid plans |
| Actual DMControl cart balance/move, 100 fresh queries | 100/100 | **100/100** | MuJoCo: all 100; all raw endpoint errors < 1e-3 |

The ordinary-FLASK car/drone rows are historical, different-environment task
cohorts; compact original per-case result extracts and original-file hashes are
in `evidence/ordinary_flask_*.json`. They are not paired comparisons with the
residual cart or new fork reruns.

The native cart task here is `native_balance_move`, not the swingup cohort.

Saved hard paths overlap development queries and are not ten new independent
queries. The 3986 plant replays are not 3986 independent MuJoCo validations.
Rejections are not proofs of infeasibility. This table makes no claim about the
other learned/native benchmark environments.

The exact-affine local solve has a 17.4 microsecond warm median versus 45.2
microseconds for its paired RK4 comparison (1000 identical queries). General
held-actuator refinement costs milliseconds. The fresh native-cart **whole
planning** median is 1.12484 seconds, p95 31.36006 seconds, maximum 57.90553 seconds;
search median is 1.12022 seconds and separately timed end refinement median is
0.002190 seconds. Cache setup is separate. Native edge qualification is already
included in search. Execution/reconnection time is excluded from planning time.
Do not infer universal microsecond whole-path performance.

## Reproduce native execution without the learning repository

Install NumPy and MuJoCo into your chosen Python environment, then replay every
saved command sequence against the expanded native cart model:

```bash
python -m pip install numpy mujoco
python extensions/flask_residual/native_tasks/replay_cart.py \
  --queries extensions/flask_residual/evidence/native_cart_protocol.json \
  --traces extensions/flask_residual/evidence/native_cart_command_traces.jsonl \
  --out /tmp/flask-cart-native-replay.json
```

To search again on the bundled physical queries, use the C++ executable described
in the native-task guide. Searches retain their tree and have no total deadline.
Recorded queries, commands, timings, native outcomes and content hashes are
included; historical failures/limits remain in the report and original summaries.

## Scope of the review

Suggested reading order: this guide; PDF; `connector.hpp`; `affine_connector.hpp`;
`ompl_rrtconnect.hpp`; `sampled_decode.hpp`; then optional `native_tasks/`.
The extension's [submission scope](extensions/flask_residual/SUBMISSION.md) and
[primary-source/model provenance](extensions/flask_residual/SOURCES.md) delimit
the claim. Partial flatness and residual integration predate this work. The
contribution is the optional connector, affine specialization, execution-aware
analytical planning and its qualification, not global optimality of RRTConnect,
arbitrary hybrid/contact handling, or robustness to an unknown physical model.

This is a research review candidate. It has not been submitted to, merged by,
or endorsed by OMPL, KavrakiLab or the FLASK authors.
