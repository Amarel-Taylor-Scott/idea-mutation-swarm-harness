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

## Multi-Domain Evolutionary Benchmarks, 20-Worker WAL Chaos & Grok Bot Cloud-PC Kit (`v0.3.0`)

Run all three verifiable domains (Hard `15x15` BFS spatial level design, 3-Tier Semantic Router Cascade with `p95` latency cliffs, and 5-Axis TIES/DARE/KL Weight-Space Adapter Merging) plus the 20-worker concurrent SQLite WAL chaos stress test:

```bash
PYTHONPATH=src python3 -m idea_swarm.cli --db /tmp/chaos20.sqlite multi-ablate --out /tmp/multi_ablate.json
```

Measured 5-seed results (`90` evals/strategy):
- **Hard `15x15` Spatial Topology (52% walls, BFS):** `hybrid_island_qd_diag_ucb` scored **`100.0`** (`77.0%` solvable) vs `75.0` hillclimb (`33.6%`), `59.6` FunSearch (`0.8%`), and `42.4` blind MAP-Elites (`0.0%`).
- **3-Tier Semantic Router Cascade (`p95` cliff):** adding **Neutral-Drift Plateau Traversal** (accepting equal-fitness mutations that strictly shrink constraint violations) raised `hybrid_island_qd_diag_ucb` from `67.6 -> 85.6` (max `100`), beating hillclimb (`80.4`), FunSearch (`66.6`), and blind MAP-Elites (`66.6`).
- **5-Axis Weight-Space Adapter Algebra (TIES/DARE/KL):** adding **Memetic Multi-Deficit Repair + Elite-Biased Tournament + Thompson Bandit** (`portfolio_qd_thompson_xover`) scored **`98.8`** (max `100`, `6.8` QD niches, `34.2%` mint-gate pass), beating hillclimb (`94.6`, `3.6` QD), FunSearch (`92.0`), and blind MAP-Elites (`85.4`).
- **20-Worker SQLite WAL Chaos Stress Test:** `120/120` tasks done (`0` lost, `0` SQLite lock errors, `22/22` abrupt worker-crash stale leases reclaimed, `11` transient 503 retries recovered, `31` bilateral board messages, `1.47s`, zero duplicate-evidence confidence inflation).

Run the zero-dependency Grok Bot / Cloud-PC bilateral Org Brain kit inside any isolated `python3 -I` container:

```bash
PYTHONPATH=src python3 -m idea_swarm.cli cloud-pc --workspace /tmp/grokbot_cloud_pc_ws
```

## Execution Tracing, Deterministic Replay Diff & Protocol Index (`v0.4.0`)

Record cryptographically hashed spans (`input_hash`, `output_hash`, `duration_ms`, `verifier_verdict`, `receipt_sha256`) to append-only JSONL and SQLite WAL via `TraceRecorder`, diff any two runs step-by-step to isolate exact divergence points via `diff_traces`, and query the grid-governed index of search protocols (`S1-S5`), meta-harnesses (`H1-H4`), and verification checklists (`C1-C4`):

```bash
# Search built-in agent search protocols, meta-harnesses, and verification checklists
PYTHONPATH=src python3 -m idea_swarm.cli protocols --query "gitlab multi-forge"

# Diff two execution trace JSONL files to pinpoint exact divergence steps
PYTHONPATH=src python3 -m idea_swarm.cli trace-diff --baseline /tmp/run_a.jsonl --candidate /tmp/run_b.jsonl
```

## Continuous Bit Mutator, User-Specific Retrieval, Site Index & 1M+ Scale Planner (`v0.5.0`)

Built on `config/scale_1m_and_site_index_grid.json` (zero hardcoded magic numbers):
- **`BitMutatorHarness` (`bit_mutator_harness.py`)**: 7-dimension diagnostic audit + non-fabricating enrichment (`asked_as`, hyphen/camelCase `other_names`, grounded typed `attributes`, `labels`, `short`) emitting verified `POST /bits/add` patches and SHA-256 `TraceRecorder` receipts.
- **`UserScopedRetrievalEngine` (`user_retrieval.py`)**: Hard trust-zone, tenant, and client namespace isolation (zero cross-tenant or cross-client leakage), strict 5-axis scoring (`relevance`, `reliability`, `confidence`, `novelty`, `applicability`), source-fingerprint deduplicated outcome receipt learning (`worked`/`stale`/`broken_link`), and automatic top-3 external Site Index fallback when local match `< 70`.
- **`SiteIndexBandit` + `DemandLatticeGapHarvester` + `ScaleArchitecturePlanner` (`research_routine_harness.py`)**: UCB1 adaptive source selector across 16 open high-yield APIs/lakes (`1.38M+` estimated bit yield), stratified probing over the `3,773,952`-cell demand lattice without bloating D1, and exact sharded D1 + Vectorize + R2 capacity calculations.

```bash
# Diagnose and enrich thin knowledge bits into POST /bits/add patches
PYTHONPATH=src python3 -m idea_swarm.cli mutate-bits --input /tmp/thin_bits.jsonl

# Generate a sharded 1.2M+ public-bit capacity plan, UCB1 source picks, and stratified lattice probes
PYTHONPATH=src python3 -m idea_swarm.cli scale-plan --target-bits 1200000
```

## Sparse 3.77M Cascade Factorization & Beyond-10GB Sharded D1+R2 Architecture (`v0.6.0`)

Built on `config/sparse_cascade_and_sharding_grid.json` using live measured production byte overhead (`8,924 B/bit` on `teleion-flexible-fabric-ledger`):
- **`SparseLatticeCascadeEngine` (`sparse_cascade_and_sharding.py`)**: Losslessly collapses the `3,773,952`-cell lattice (`24 x 52 x 18 x 14 x 3 x 4`) by **1,359x** into `2,776` canonical + sparse delta bits (`776` core cascade bits + `2,000` sparse `(archetype, jurisdiction, slot)` deltas) resolved across 4 layers (`Universal -> Archetype -> Jurisdiction -> Sparse Delta + Private Tenant`) with lazy cache-on-miss escalation when `< 70`.
- **`BeyondTenGbShardedRouter` (`sparse_cascade_and_sharding.py`)**: Splits heavy bodies/examples/edges into immutable content-addressed Cloudflare R2 objects (`cas/bits/<sha256>.json`), shrinking hot D1 index storage by `~7.4x` (`8,924 B -> ~1,200 B/bit`), and routes bits/queries across 8 to 64 domain-partitioned D1 shards (`10 GB` each) + multi-Vectorize indexes cleanly to `10M-50M+` bits.

```bash
# Compute 3.77M lattice compression and beyond-10GB D1+R2+Vectorize scaling tiers (1M to 50M bits)
PYTHONPATH=src python3 -m idea_swarm.cli cascade-plan
```

## Federated Multi-Mirror Storage & Distilled TAEDRI/Baltor Core (`v0.7.0`)

Built on `config/federated_storage_and_taedri_grid.json`:
- **`FederatedStorageRouter` (`federated_storage.py`)**: Content-addressed (`sha256`, Baltor-style `blobs/sha256/<ab>/<digest>`) placement router across Cloudflare R2, GitHub Raw, HuggingFace Parquet, AWS S3 ETL, and Private Cold Vault enforcing Trust-Zone firewalls, `$0` public egress protection, and SHA-256 failover verification.
- **Distilled TAEDRI & Baltor Primitives (`taedri_baltor_mechanisms.py`)**: `ChainFusionCompiler` (co-adoption composite kits/fusions), `WinnersCurseShrinkageEstimator` (breadth-corrected empirical Bayes selection), `NegativeTwinNogoodLedger` (context-qualified failure regimes), `SubgraphMemoizationCache` (byte-identical sub-graph reuse), `FencedLeaseAndBarrenLoopGuard` (monotonic fencing tokens + barren-reselection circuit breaker), and `DeterministicRepresentationExpander` (zero-model multi-plane recall expansion gated on held-out ablation).

```bash
# Plan multi-mirror placement for a 120 MiB public Parquet dataset at 200 RPM
PYTHONPATH=src python3 -m idea_swarm.cli storage-route --artifact-id public-lake-v1 --visibility public --format parquet --size-mb 120 --rpm 200
```

## Zero-Downtime Storage & AIMD Compute Autoscaling (`v0.8.0`)

Built on `config/autoscaler_grid.json`:
- **`WarmPoolShardAutoscaler` (`autoscaler.py`)**: Maintains pre-bound `warm_standby` D1 shards (empty D1 DBs cost `$0`), atomically seals active shards readonly at `65%` of 10 GB (`80%` of 5M for Vectorize), promotes a warm standby in zero deploy cycles with zero write loss, emits replenishment provisioning orders when standby drops `< 2`, and auto-evicts whale tenants (`>= 100K` bits) onto dedicated cellular D1 databases.
- **`AimdSwarmWorkerAutoscaler` (`autoscaler.py`)**: Closed-loop TCP-style AIMD concurrency & pacing controller scaling across `local -> GitHub Actions matrix -> AWS Fargate Spot`, halving workers & doubling spacing immediately on `429`/`503` or `p95 >= 1500 ms` spikes, and hard-blocking paid cloud burst tiers when daily spend hits the configured ceiling.

```bash
# Simulate 0 -> 15M public bits with zero-downtime shard/Vectorize rotation and AIMD burst backpressure
PYTHONPATH=src python3 -m idea_swarm.cli autoscale-sim --total-bits 15000000
```

## Geo-Scoped Regional Intelligence (24 Live Streams) & Cold-Lake / Outcome-Learning (`v1.1.0`)

Built on `config/spatial_intelligence_grid.json` and `config/cold_lake_and_outcomes_grid.json`:
- **`SpatialScopeHarvester` (`spatial_harvester.py`)**: Declarative `row_mapping` regional intelligence harvester covering **24 live free `.gov` & municipal open-data streams** across US metros (NOAA/NWS severe weather, NASA EONET wildfires & natural hazards, USGS live earthquakes, OpenFEMA federal disaster declarations, Chicago permits + 311, NYC DOB + 311, San Francisco fire + building permits, Seattle permits + live Fire 911, Austin, Los Angeles LADBS with APN parcels, Dallas with valuations, Philadelphia, New Orleans, Kansas City, Cincinnati, Mesa/Phoenix metro, Montgomery County/DC metro, Baton Rouge, Honolulu, and Cambridge/Boston metro).
- **`ColdLakeAndBuildKitClient` & `OutcomeReceiptLearner` (`cold_lake_and_outcomes.py`)**: Zero-D1 Cloudflare R2 Cold-Lake shard query client (`/cold-lake.json`), 1-call `/build-kit.json` fetcher (`breaking_changes` + `nogoods` + `code_contracts` + `checklist`), and source-fingerprint-deduplicated outcome receipt learning (`worked`/`partial`/`stale`/`broken_link`) with TAEDRI Winner's-Curse shrinkage.
- **TAEDRI North-Star Runtime (`north_star_adapters.py`)**: `DeterministicAdapterSynthesizer`, `MultiResolutionANNIndex`, `BoundVerifier`, and `DeterministicQueryDecomposer`.

```bash
# Harvest live public regional alerts, disasters, earthquakes, fires, and municipal permits
PYTHONPATH=src python3 -m idea_swarm.cli harvest-geo --out /tmp/live_regional_bits.jsonl
```

## Engineering Quality Gates, Mutation-Kill Verification & Paired A/B Usefulness Benchmark (`v1.0.0`)

Built on `config/quality_and_ab_benchmark_grid.json`:
- **`TraceToRegressionCompiler` (`quality_gates.py`)**: Compiles failing/error execution trace spans into deduplicated, secret-redacted regression fixtures automatically so production incidents never repeat.
- **`MutationKillVerifier` (`quality_gates.py`)**: Injects targeted semantic mutants into critical functions and fails closed if a test suite kills fewer than `min_mutation_kill_pct` (`90%`).
- **`ResourceLeakGuard` (`quality_gates.py`)**: Audits `/proc/self/fd` deltas around workloads to prove zero file-descriptor leaks across repeated SQLite WAL swarm sessions.
- **`IntelUsefulnessABHarness` (`usefulness_benchmark.py`)**: Runs live paired With-Intel vs Without-Intel A/B usefulness benchmarks across 18 multi-domain tasks against `/ask.json` and `/geo.json`, scoring grounded primary-source lift and TAEDRI shrinkage-adjusted quality.

```bash
# Run the live 18-task paired With-Intel vs Without-Intel usefulness benchmark
PYTHONPATH=src python3 -m idea_swarm.cli ab-bench --out /tmp/live_ab_receipt.json
```

## Context-Aware Retrieval, Multi-Embedding Spaces & Typed DAG Solutioning (`v1.2.0`)

Built on `config/context_retrieval_and_solutioning_grid.json` (ported from Baltor & TAEDRI retrieval principles):
- **`PromptContextProfiler` (`context_retrieval_and_solutioning.py`)**: Extracts 5 deterministic context lenses (`intent_mode`, `problem_solution_pairs`, fail-closed `FacetFilter` situation rules, operating profile `jurisdictions`/`stack`/`sector`, and `prompt_preferences`) from any prompt + user profile.
- **`ContextAwareMultiPlaneRetriever` (`context_retrieval_and_solutioning.py`)**: Scores candidates across **5 strictly separated axes** (`relevance`, `reliability`, `confidence`, `novelty`, `applicability`) so user intent, operating situation, and prompt preferences boost `applicability` and enforce fail-closed facet filters while **never inflating factual `confidence`**.
- **`EmbeddingSpaceRegistry`**: Content-addressed `space_id` (`model|revision|dims|norm|dist`), fail-closed `require_same_space`, and Matryoshka prefix truncation validation across named channels (`title_intent`, `typed_io_edge`, `refusals_nogoods`, `worked_example`).
- **`TypedDagRouteSolver`**: Bounded typed `start_types -> target_type` DAG composer with automatic zero-eval `DeterministicAdapterSynthesizer` bridge insertion and SHA-256 `RouteIR` replay receipts.

## Run Tests & Conformance Gates

```bash
PYTHONPATH=src python3 -m pytest -v
```

## License

MIT. See `LICENSE`.
