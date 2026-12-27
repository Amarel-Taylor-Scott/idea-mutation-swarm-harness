"""Multi-axis deterministic and LLM-hookable idea mutation and deepening operators."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from .archive import IdeaNode
from .canonical import content_sha256
from .grid_runtime import NodeGridRuntime


class IdeaMutator:
    """
    Mutates seed and elite ideas systematically across grid-defined orthogonal operators,
    pushing ideas deeper across L0..L4 specification rungs and supporting optional external
    model synthesis hooks while remaining 100% runnable deterministically offline.
    """

    def __init__(
        self,
        grid: NodeGridRuntime,
        synthesis_hook: Optional[Callable[[IdeaNode, Dict[str, Any], Optional[IdeaNode]], Dict[str, Any]]] = None,
    ) -> None:
        self.grid = grid
        self.synthesis_hook = synthesis_hook
        self._ops = {op["id"]: op for op in grid.operators()}

    def available_operators(self) -> List[Dict[str, Any]]:
        return list(self._ops.values())

    def mutate(
        self,
        parent: IdeaNode,
        operator_id: str,
        partner: Optional[IdeaNode] = None,
        regime: Optional[Dict[str, Any]] = None,
    ) -> IdeaNode:
        if operator_id not in self._ops:
            raise ValueError(f"Unknown mutation operator: {operator_id}")
        op = self._ops[operator_id]
        max_depth = int(self.grid.get("max_depth_rung"))
        rungs = self.grid.depth_rungs()
        next_depth = min(max_depth, parent.depth_rung + int(op.get("depth_delta", 1)))
        rung_name = rungs[min(next_depth, len(rungs) - 1)] if rungs else f"L{next_depth}"

        parent_ids = [parent.node_id]
        if partner is not None and partner.node_id != parent.node_id:
            parent_ids.append(partner.node_id)

        controls = list(dict.fromkeys(parent.controls))
        components = list(dict.fromkeys(parent.components))
        gates = list(dict.fromkeys(parent.verification_gates))
        micro_plan = dict(parent.micro_model_plan)
        tags = list(dict.fromkeys(parent.tags + [operator_id, rung_name]))

        if self.synthesis_hook is not None:
            custom = self.synthesis_hook(parent, op, partner)
            title = str(custom.get("title") or f"{parent.title} [{op['label']}]")
            thesis = str(custom.get("thesis") or parent.thesis)
            controls = list(dict.fromkeys(controls + list(custom.get("controls") or [])))
            components = list(dict.fromkeys(components + list(custom.get("components") or [])))
            gates = list(dict.fromkeys(gates + list(custom.get("verification_gates") or [])))
            micro_plan.update(dict(custom.get("micro_model_plan") or {}))
        else:
            title, thesis = self._deterministic_mutate(
                parent=parent,
                op=op,
                rung_name=rung_name,
                partner=partner,
                regime=regime,
                controls=controls,
                components=components,
                gates=gates,
                micro_plan=micro_plan,
            )

        prefix_len = int(self.grid.get("receipt_hash_prefix_len"))
        cid = content_sha256(
            {
                "parents": parent_ids,
                "operator_id": operator_id,
                "depth": next_depth,
                "title": title,
                "controls": controls,
            },
            prefix_len,
        )
        node_id = f"idea-{operator_id[:prefix_len]}-{cid}"
        return IdeaNode(
            node_id=node_id,
            title=title,
            thesis=thesis,
            depth_rung=next_depth,
            parent_ids=parent_ids,
            operator_id=operator_id,
            controls=controls,
            components=components,
            verification_gates=gates,
            micro_model_plan=micro_plan,
            evidence=list(parent.evidence),
            tags=tags,
        )

    def _deterministic_mutate(
        self,
        parent: IdeaNode,
        op: Dict[str, Any],
        rung_name: str,
        partner: Optional[IdeaNode],
        regime: Optional[Dict[str, Any]],
        controls: List[str],
        components: List[str],
        gates: List[str],
        micro_plan: Dict[str, str],
    ) -> tuple[str, str]:
        op_id = op["id"]
        if op_id == "decompose_layers":
            components.extend(["data_plane_contract", "control_plane_grid", "verifier_plane", "recovery_plane"])
            controls.extend(["typed_io_contract", "fail_closed_gate"])
            gates.append("schema_contract_roundtrip_check")
            title = f"{parent.title} [Layered Contract {rung_name}]"
            thesis = (
                f"{parent.thesis} Decomposed into four explicit planes (data, control grid, deterministic verifier, "
                f"and crash recovery) with typed input/output contracts."
            )
        elif op_id == "invert_assumptions":
            components.extend(["edge_local_fast_path", "async_durable_queue", "frontier_escalation_door"])
            controls.extend(["bounded_queue", "idempotency_key", "backoff_jitter"])
            gates.append("inverted_constraint_ab_test")
            title = f"{parent.title} [Inverted Edge-First {rung_name}]"
            thesis = (
                f"{parent.thesis} Assumption inverted: shifts steady-state execution from synchronous frontier calls "
                f"to bounded durable local/edge execution with explicit escalation triggers."
            )
        elif op_id == "cross_pollinate" and partner is not None:
            components.extend(partner.components)
            controls.extend(partner.controls)
            controls.extend(["canonical_hash", "optimistic_compare_and_swap"])
            gates.extend(partner.verification_gates)
            gates.append("cross_niche_interface_compatibility_check")
            title = f"Hybrid: {parent.title} x {partner.title}"
            sample_limit = int(self.grid.get("scenario_branch_factor"))
            thesis = (
                f"Composite synthesis combining '{parent.title}' with '{partner.title}': "
                f"merges mechanisms ({', '.join(components[:sample_limit])}) under shared canonical receipts."
            )
        elif op_id == "stress_scenario_inject":
            target_regimes = [regime] if regime is not None else self.grid.scenario_regimes()
            injected_names: List[str] = []
            for reg in target_regimes:
                injected_names.append(str(reg["id"]))
                controls.extend(list(reg.get("required_controls") or []))
            gates.extend(["wal_cold_restart_replay_test", "duplicate_evidence_anti_inflation_test"])
            title = f"{parent.title} [Stress-Hardened {rung_name}]"
            thesis = (
                f"{parent.thesis} Hardened against adversarial operational regimes ({', '.join(injected_names)}) "
                f"with WAL lease reclamation, source-fingerprint deduplication, and dead-letter isolation."
            )
        elif op_id == "micro_model_distill":
            micro_plan.update(
                {
                    "micro_model": "8M-600M static-embedding + grammar-constrained specialist",
                    "adapter_weight_edit": "LoRA/SVF deltas merged via DARE-TIES or KL-bounded Model Soup under headroom gate",
                    "semantic_router": "Tier 0 exact rules -> Tier 1 Model2Vec -> Tier 2 calibrated confidence escalation",
                    "tool_writer_meta_loop": "Large frontier model authors deterministic tools, tests, and synthetic axes offline",
                }
            )
            controls.extend(["semantic_router_cascade", "micro_model_adapter", "headroom_gate"])
            gates.extend(["pretrain_headroom_gate", "postmerge_kl_and_sha256_mint_gate"])
            title = f"{parent.title} [Micro-Model & Weight-Space Loop {rung_name}]"
            thesis = (
                f"{parent.thesis} Distilled into a hybrid execution loop where a large model writes tools and corpora "
                f"offline while semantic routers, micro-models, and weight-space-edited adapters handle steady-state load."
            )
        else:
            controls.extend(["wal_persistence", "lease_ttl_reclaim", "atomic_receipt", "sqlite_wal_lock", "source_fingerprint_dedup", "independent_source_cap", "dead_letter_queue"])
            components.extend(["node_grid_spec", "canonical_receipt_ledger", "bfs_state_explorer"])
            gates.extend(["zero_hardcoded_ast_gate", "domain_agnostic_naming_gate", "canonical_sha256_replay_gate"])
            title = f"{parent.title} [Deepened Concrete Spec {rung_name}]"
            thesis = (
                f"{parent.thesis} Deepened to concrete specification rung {rung_name} with NodeGrid bounds, "
                f"bounded BFS verification, crash-safe WAL persistence, and mechanical AST conformance gates."
            )

        # Deduplicate in place preserving order
        controls[:] = list(dict.fromkeys(controls))
        components[:] = list(dict.fromkeys(components))
        gates[:] = list(dict.fromkeys(gates))
        return title, thesis
