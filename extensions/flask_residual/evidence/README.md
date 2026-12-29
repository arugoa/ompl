# Evidence scope and identities

`paper/summary.json` and `paper/release_receipt.json` are the sealed historical
v2 contribution evidence. Their original source paths/commits are retained for
provenance, not asserted to be the layout of this fork. Historical native-cart
files similarly retain the original source identity and timing measurements.

`connector_preservation.json` verifies byte identity of all original C++
connector/example/benchmark files after relocation. Packaging/CMake, independent
NumPy validation and review documents were adapted for a self-contained OMPL fork.
`fork_source_identity.json` records relocated current source hashes.

`fork_native_replay100.json` is a fresh replay of all100 saved native-cart command
sequences with the bundled expanded model. It validates execution, not a new
planning run. `fork_portable_numpy_validation.json` replays the selected40
analytical traces using standalone NumPy equations. Neither requires the parent
learning repository.

`fork_validation.json` records the fresh build/regression/native-query smoke
qualification on this fork's official OMPL revision. Its test/benchmark scope is
separate from the historical100-query search cohort. Raw logs stay in the local
ignored build directory; source/summary and compact receipts are committed.

No checkpoint, private dataset, simulator state cache, build binary, credential,
or unrelated parent-repository change is included.
