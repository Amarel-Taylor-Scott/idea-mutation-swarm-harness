"""NodeGrid configuration runtime with ParameterBounds clamping, GridLedger, and Boundary Auto-Expansion."""

from __future__ import annotations

import copy
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .canonical import content_sha256


class GridLedger:
    """Tracks configuration cell promotion through the verified lifecycle."""

    def __init__(self, allowed_states: List[str], initial_state: str) -> None:
        if not allowed_states:
            raise ValueError("allowed_states must be non-empty")
        if initial_state not in allowed_states:
            raise ValueError(f"Unknown initial_state: {initial_state}")
        self.allowed_states = list(allowed_states)
        self.state = initial_state
        self.history: List[Dict[str, str]] = [
            {
                "state": initial_state,
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "reason": "initialized",
            }
        ]

    def transition(self, next_state: str, reason: str) -> None:
        if next_state not in self.allowed_states:
            raise ValueError(f"Invalid ledger state: {next_state}")
        curr_idx = self.allowed_states.index(self.state)
        next_idx = self.allowed_states.index(next_state)
        if next_idx < curr_idx:
            raise ValueError(f"Cannot regress ledger state from {self.state} to {next_state}")
        self.state = next_state
        self.history.append(
            {
                "state": next_state,
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "reason": reason,
            }
        )


class NodeGridRuntime:
    """Resolves clamped parameter cells from an external JSON NodeGrid specification."""

    def __init__(self, spec: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None) -> None:
        self.spec = copy.deepcopy(spec)
        self.generation: int = int(self.spec.get("generation", 1))
        self.schema_id: str = str(self.spec.get("schema_id") or "")
        self.ledger = GridLedger(
            list(self.spec.get("ledger_states") or []),
            str(self.spec.get("active_ledger_state") or "represented"),
        )
        self.cell: Dict[str, Any] = {}
        self.saturated_axes: List[str] = []
        self._resolve_cell(overrides or {})
        self._validate_constraints()

    @classmethod
    def from_file(cls, grid_path: Path, overrides: Optional[Dict[str, Any]] = None) -> "NodeGridRuntime":
        raw = json.loads(Path(grid_path).read_text(encoding="utf-8"))
        return cls(raw, overrides=overrides)

    def _resolve_cell(self, overrides: Dict[str, Any]) -> None:
        params = self.spec.get("parameters") or {}
        for name, pspec in params.items():
            ptype = pspec.get("type")
            raw_val = overrides.get(name, pspec.get("active"))
            if ptype == "integer_range":
                low = int(pspec["low"])
                high = int(pspec["high"])
                val = int(raw_val)
                clamped = max(low, min(high, val))
                self.cell[name] = clamped
                if clamped >= high and high > low:
                    self.saturated_axes.append(name)
            elif ptype == "boolean":
                self.cell[name] = bool(raw_val)
            elif ptype == "choice":
                values = list(pspec.get("values") or [])
                if raw_val not in values:
                    raise ValueError(f"Parameter '{name}' value '{raw_val}' not in {values}")
                self.cell[name] = raw_val
            else:
                raise ValueError(f"Unsupported parameter type '{ptype}' for '{name}'")

    def _validate_constraints(self) -> None:
        c = self.cell
        if c["evidence_base_confidence"] + c["max_independent_bonus_cap"] > c["confidence_scale_max"]:
            raise ValueError("Constraint failed: evidence_base_confidence + max_independent_bonus_cap exceeds max")
        if c["intel_min_level"] >= c["intel_max_level"]:
            raise ValueError("Constraint failed: intel_min_level must be strictly below intel_max_level")

    def get(self, key: str) -> Any:
        return self.cell[key]

    def operators(self) -> List[Dict[str, Any]]:
        return list(self.spec.get("operators") or [])

    def depth_rungs(self) -> List[str]:
        return list(self.spec.get("depth_rungs") or [])

    def scenario_regimes(self) -> List[Dict[str, Any]]:
        return list(self.spec.get("scenario_regimes") or [])

    def worker_roles(self) -> List[str]:
        return list(self.spec.get("worker_roles") or [])

    def scoring_weights(self) -> Dict[str, int]:
        return dict(self.spec.get("scoring_weights") or {})

    def scoring_divisor(self) -> int:
        return int(self.spec["scoring_divisor"])

    def cell_fingerprint(self) -> str:
        return content_sha256(
            {"schema_id": self.schema_id, "generation": self.generation, "cell": self.cell},
            int(self.cell["receipt_hash_prefix_len"]),
        )

    def auto_expand_boundaries(self, observed_saturated_axes: Optional[List[str]] = None) -> Tuple["NodeGridRuntime", List[str]]:
        """
        Boundary Auto-Expansion: when empirical optima saturate an integer_range high bound,
        generate a new NodeGrid generation expanding those parameter axes proportionally.
        """
        if not self.cell.get("enable_boundary_auto_expand", False):
            return self, []
        axes = sorted(set(self.saturated_axes) | set(observed_saturated_axes or []))
        new_spec = copy.deepcopy(self.spec)
        factor_pct = int(self.cell["boundary_expansion_factor_pct"])
        scale_divisor = int(self.cell["confidence_scale_max"])
        expanded: List[str] = []
        for axis in axes:
            pspec = (new_spec.get("parameters") or {}).get(axis)
            if not pspec or pspec.get("type") != "integer_range":
                continue
            if axis == "confidence_scale_max":
                continue
            old_high = int(pspec["high"])
            new_high = max(old_high + 1, (old_high * factor_pct) // scale_divisor)
            if new_high > old_high:
                pspec["high"] = new_high
                expanded.append(axis)
        if not expanded:
            return self, []
        new_spec["generation"] = self.generation + 1
        new_spec["active_ledger_state"] = "proposed"
        next_runtime = NodeGridRuntime(new_spec, overrides=self.cell)
        next_runtime.ledger.transition("verified", f"boundary_auto_expanded:{','.join(expanded)}")
        return next_runtime, expanded
