# Optional analytical native-clock example

These adapters belong to analytical planning only. They are not used as a hidden
native-simulator oracle for a learned chart. The generic continuous connector
remains under `../include/flask_residual/`.

- `native_cart.hpp`: actual DMControl cart mass, inertia, damping, force bounds
  and declared RK4 physics clock. No engine is called during C++ search.
- `cart_steering.hpp`: upright linearization supplies an initial coefficient
  guess only; the full nonlinear model must qualify every result.
- `grid_refined.hpp`: bounded 2x integration-grid retries for verified grid
  mismatches, with unchanged constraints/tolerances.
- `native_held.hpp`: endpoint refinement for the declared physical command hold
  and native integration clock; adaptive central/one-sided sensitivities.
- `native_graph.hpp`: admit an edge only after native-held qualification; carry
  the complete physical state across the extracted path, without resets.
- `continuous_session.hpp`: one retained author RRTConnect tree; whole-path
  rejection retains the tree, and search has no total time limit.

Build via the root reviewer guide. To rerun one original query:

```bash
# First line contains model coefficients/command interval; second is query 0.
head -n 2 extensions/flask_residual/evidence/native_cart_queries.txt > /tmp/cart-query0.txt
build/residual/extensions/flask_residual/residual_native_cart \
  /tmp/cart-query0.txt /tmp/cart-query0-commands.jsonl > /tmp/cart-query0-planning.jsonl
python extensions/flask_residual/native_tasks/replay_cart.py \
  --queries extensions/flask_residual/evidence/native_cart_protocol.json \
  --traces /tmp/cart-query0-commands.jsonl --expected-executions 1 --out /tmp/cart-query0-native.json
```

These are the original `native_balance_move` queries, not a swingup score.

Run the full query file instead of `/tmp/cart-query0.txt` for all100. Seeds,
endpoints, actual force bounds and original0.05s holds are preserved. The driver
checks analytic/native-held validity and outputs every accepted command. Native
MuJoCo replay is separate. Local refinement time is already a component of
search/end refinement; do not add it again to planning wall time. Reconnection
statistics, if added, must report median wall time per call, not accumulated sums.

`cartpole.xml` is an expanded serialization of the original dm_control cartpole
model, generated with MuJoCo. It is self-contained (no external assets).
Original model: <https://github.com/google-deepmind/dm_control/tree/main/dm_control/suite/cartpole.xml>.
The model retains its Apache-2.0 license, reproduced in `LICENSE-DMCONTROL`.
All other new extension files use the contribution's BSD-3-Clause license.
This licensing distinction also applies when redistributing the fork.

The100-case historical native task results are archived under `../evidence/`.
The local analytical cart examples in the sealed PDF use different physical
parameters and command periods; they are not substituted for this native task.
