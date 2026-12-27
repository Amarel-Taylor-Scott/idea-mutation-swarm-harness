# idea-mutation-swarm-harness

Zero-dependency (pure Python 3.10+ stdlib), grid-governed, MIT-licensed framework combining:

1. **MAP-Elites / Quality-Diversity Idea Archive (`archive.py`)**: Evolves seed concepts across `(depth_rung x novelty_bin x resilience_bin)` niches so mutations deepen systematically (`L0` seed -> `L4` concrete micro-model & weight-space distillation loop) without collapsing into homogeneous copies.
2. **Six Orthogonal Mutation & Deepening Operators (`mutator.py`)**: `decompose_layers`, `invert_assumptions`, `cross_pollinate`, `stress_scenario_inject`, `deepen_concrete_spec`, and `micro_model_distill`, runnable deterministically offline or plugged into any frontier LLM synthesis hook.
3. **Bounded-BFS Branching Scenario Simulator & 5-Axis Contextual Scorer (`scenario_engine.py`)**: Stress-tests every mutated design against operational regimes (burst overload, cold crash, duplicate-evidence inflation, schema drift, latency/cost ceiling, multi-writer races) and evaluates `relevance`, `reliability`, `confidence`, `novelty`, and `applicability` separately with **source-fingerprint deduplication** so echoing workers cannot inflate confidence.
4. **Crash-Proof SQLite WAL Persistent Swarm Runtime (`persistent_swarm.py`)**: Atomic task leases, TTL expiry & cold-crash lease reclamation, idempotent enqueue keys, dead-letter isolation, bilateral worker message board, and canonical SHA-256 receipts.
5. **NodeGrid Configuration & Boundary Auto-Expansion (`grid_runtime.py`)**: Zero hardcoded magic numbers inside operational logic (enforced mechanically by `ZeroHardcodedValuesAstGate`), full `GridLedger` promotion tracking, and automatic generation `N+1` boundary expansion when optima saturate grid ceilings.
6. **Org Brain / Intel JSONL Compiler (`intel_emitter.py`)**: Exports verified elite designs with typed attributes and lineage `connections` straight into second-format `graph/items.jsonl` feeds.

## Quickstart

```bash
PYTHONPATH=src python3 -m idea_swarm.cli \
  --db /tmp/demo_swarm.sqlite \
  run \
  --seeds examples/seed_ideas.json \
  --rounds 3 \
  --export-intel /tmp/mutated_elites.jsonl
```

## Controlled Evolutionary Paradigm Ablation (`v0.2.0`)

Run the built-in 5-seed head-to-head evolutionary paradigm lab (`random_hillclimb`, `island_funsearch`, `map_elites_qd`, and `hybrid_island_qd_diag_ucb` combining Multi-Island MAP-Elites + TextGrad-style Diagnostic Deficit Repair + AFlow-style UCB1 Adaptive Operator Bandits):

```bash
PYTHONPATH=src python3 -m idea_swarm.cli ablate --out /tmp/ablation_receipt.json
```

Measured 5-seed results (`72` evaluations per strategy on BFS-verified spatial level topology):
- `hybrid_island_qd_diag_ucb`: **`100.00`** mean best fitness (`5/5` seeds perfect), **`69.2%`** BFS solvable rate, **`4.4`** QD niches
- `island_funsearch`: `98.40` mean best fitness, `38.8%` solvable rate, `4.2` QD niches
- `random_hillclimb`: `80.00` mean best fitness, `34.8%` solvable rate, `3.2` QD niches
- `map_elites_qd` (blind QD without diagnostic repair): `79.20` mean best fitness, `9.8%` solvable rate, `4.8` QD niches

## Run Tests & Conformance Gates

```bash
PYTHONPATH=src python3 -m pytest -v
```

## License

MIT. See `LICENSE`.
