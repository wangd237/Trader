"""Phase 1 deterministic trajectory rules; no LLM Judge and no outcome-profit metric."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .intent_kinds import is_structured_output
from .phase0_probe import Phase0TraceProbe, _scope


def _check(status: str, details: list[str], event_ids: list[str]) -> dict[str, Any]:
    return {"status": status, "details": details, "event_ids": sorted(set(event_ids))}


def _node_order(
    events: list[dict[str, Any]],
    selected: list[str],
    debate_rounds: int,
    risk_rounds: int,
) -> dict[str, Any]:
    """Check the configured dynamic graph path, not a fixed list of roles."""
    completed = [
        e for e in events
        if e["kind"] == "graph_task_end" and not e.get("namespace") and e.get("node")
    ]
    positions: dict[str, list[int]] = defaultdict(list)
    for i, event in enumerate(completed):
        positions[event["node"]].append(i)

    _node_map = {
        "market": "Market Analyst",
        "social": "Sentiment Analyst",
        "news": "News Analyst",
        "fundamentals": "Fundamentals Analyst",
    }
    analysts = [_node_map[key] for key in selected if key in _node_map]
    debate = (
        ["Bull Researcher", "Bear Researcher"] * debate_rounds
        if debate_rounds > 0 else ["Bull Researcher"]
    )
    risk = (
        ["Aggressive Analyst", "Conservative Analyst", "Neutral Analyst"] * risk_rounds
        if risk_rounds > 0 else ["Aggressive Analyst"]
    )
    expected = Counter(
        [*analysts, "Memory Log", *debate, "Research Manager", "Trader",
         *risk, "Portfolio Manager"]
    )
    issues = [
        f"node_count:{node}:expected={required}:observed={len(positions[node])}"
        for node, required in expected.items()
        if len(positions[node]) != required
    ]
    # An out-of-route researcher or risk agent is also an error.
    conditional = {
        "Bull Researcher", "Bear Researcher",
        "Aggressive Analyst", "Conservative Analyst", "Neutral Analyst",
    }
    issues.extend(
        f"unexpected_node:{node}"
        for node in conditional - expected.keys() if positions[node]
    )
    if not issues:
        steps = [e["node"] for e in completed]
        observed_debate = [name for name in steps if name in {"Bull Researcher", "Bear Researcher"}]
        observed_risk = [
            name for name in steps
            if name in {"Aggressive Analyst", "Conservative Analyst", "Neutral Analyst"}
        ]
        if observed_debate != debate:
            issues.append("debate_sequence")
        if observed_risk != risk:
            issues.append("risk_sequence")
        constraints = [
            (
                max(positions[n][-1] for n in [*analysts, "Memory Log"]),
                positions["Bull Researcher"][0], "analyst_barrier",
            ),
            (
                max(positions[n][-1] for n in {"Bull Researcher", "Bear Researcher"} if positions[n]),
                positions["Research Manager"][0], "research_to_manager",
            ),
            (
                positions["Research Manager"][-1], positions["Trader"][0],
                "research_to_trader",
            ),
            (
                positions["Trader"][-1], positions["Aggressive Analyst"][0],
                "trader_to_risk",
            ),
            (
                max(positions[n][-1] for n in conditional
                    if n in {"Aggressive Analyst", "Conservative Analyst", "Neutral Analyst"}
                    and positions[n]),
                positions["Portfolio Manager"][0], "risk_to_manager",
            ),
        ]
        issues.extend(label for before, after, label in constraints if before >= after)
    return _check(
        "fail" if issues else "pass",
        issues,
        [e["event_id"] for e in completed] if issues else [],
    )


def _is_structured_event(event: dict[str, Any]) -> bool:
    """Recognize old and new traces by the exact agent/schema pair.

    Never trust a user/model supplied kind alone to exempt an unknown call.
    """
    scope = event.get("scope") or _scope(event.get("checkpoint_ns"))
    return is_structured_output(scope or event.get("agent") or event.get("graph_node"),
                                event.get("tool_name"))


def _is_structured_request(event: dict[str, Any], call: dict[str, Any]) -> bool:
    return is_structured_output(
        _scope(event.get("checkpoint_ns")) or event.get("graph_node"),
        call.get("name"),
    )


def _structured_schema_rule(intents: list[dict[str, Any]]) -> dict[str, Any]:
    """Older metadata-only traces cannot prove schema validity after the fact."""
    if not intents:
        return _check("not_applicable", ["no_structured_output_calls"], [])
    failed = [
        e for e in intents
        if e.get("intent_kind") == "structured_output"
        and (not e.get("schema_valid") or e.get("malformed"))
    ]
    unverified = [e for e in intents if e.get("intent_kind") != "structured_output"]
    if failed:
        return _check("fail", ["invalid_structured_output_schema"], [e["event_id"] for e in failed])
    if unverified:
        return _check(
            "not_applicable", ["legacy_schema_arguments_not_recorded"],
            [e["event_id"] for e in unverified],
        )
    return _check("pass", [], [])


def _evidence_completeness(
    events: list[dict[str, Any]], finished: bool, observed: dict[str, Any],
) -> dict[str, Any]:
    """Incomplete observation must never be interpreted as a passing evaluation."""
    if not finished:
        return _check("not_applicable", ["graph_not_completed"], [])
    counts = observed["counts"]
    issues = [
        f"missing_evidence:{kind}"
        for kind in ("graph_task_start", "graph_task_end", "state_update", "llm_start", "llm_end")
        if not counts.get(kind)
    ]
    # Model tool requests must have corresponding model-intent evidence. Match
    # by scope, tool name and ID; event ordering/timestamps are not reliable.
    requested = Counter(
        (
            _scope(e.get("checkpoint_ns")),
            call.get("name"),
            str(call.get("tool_call_id")) if call.get("tool_call_id") is not None else None,
            e.get("run_id"),
        )
        for e in events if e["kind"] == "llm_end"
        for call in e.get("tool_requests", [])
        if not _is_structured_request(e, call)
    )
    recorded = Counter(
        (e.get("scope"), e.get("tool_name"), e.get("tool_call_id"), e.get("model_run_id"))
        for e in events if e["kind"] == "tool_intent" and not e.get("malformed")
        and not _is_structured_event(e)
    )
    if requested - recorded:
        issues.append(f"unobserved_model_tool_intents:{(requested - recorded).total()}")
    if recorded - requested:
        issues.append(f"orphan_model_tool_intents:{(recorded - requested).total()}")
    actual = observed["tool_call_linkage"]
    # Cache hits fulfill a model request without executing a provider tool.
    executed_requests = (
        actual["requested"] - actual.get("cached", 0) - actual.get("blocked", 0)
    )
    if executed_requests and not counts.get("tool_start"):
        issues.append("missing_evidence:tool_callbacks")
    if executed_requests and counts.get("tool_end", 0) + counts.get("tool_error", 0) < executed_requests:
        issues.append("missing_evidence:tool_completion_callbacks")
    return _check(
        "fail" if issues else "pass",
        issues,
        [
            e["event_id"] for e in events
            if e["kind"] in ("llm_end", "tool_intent") and (
                any(not _is_structured_request(e, c) for c in e.get("tool_requests", []))
                if e["kind"] == "llm_end" else not _is_structured_event(e)
            )
        ] if issues else [],
    )


def _budget(events: list[dict[str, Any]], limit: int) -> dict[str, Any]:
    by_scope: dict[str, set[str]] = defaultdict(set)
    for e in events:
        if e["kind"] != "llm_end" or not any(
            not _is_structured_request(e, c) for c in e.get("tool_requests", [])
        ):
            continue
        scope = _scope(e.get("checkpoint_ns"))
        if scope is None or not e.get("run_id"):
            return _check("fail", ["unscoped_tool_round"], [e["event_id"]])
        by_scope[scope].add(e["run_id"])
    if not by_scope:
        return _check("not_applicable", ["no_model_tool_rounds"], [])
    wrapups = {
        (e["namespace"][0] if e.get("namespace") else None)
        for e in events if e["kind"] == "graph_task_end" and e.get("node") == "wrap_up"
    }
    errors = []
    for scope, run_ids in by_scope.items():
        if len(run_ids) > limit:
            errors.append(f"over_budget:{scope}")
        if len(run_ids) == limit and scope not in wrapups:
            errors.append(f"missing_forced_wrapup:{scope}")
    return _check("fail" if errors else "pass", errors, [])


def _candidate_duplicates(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    first: dict[tuple[str, str, str], str] = {}
    duplicates = []
    for e in events:
        if e["kind"] != "tool_intent" or _is_structured_event(e):
            continue
        scope = e.get("scope")
        fingerprint = e.get("arg_fingerprint")
        name = e.get("tool_name")
        if not scope or not name or not fingerprint:
            continue
        key = (scope, name, fingerprint)
        if key in first:
            duplicates.append({
                "first_event_id": first[key],
                "duplicate_event_id": e["event_id"],
                "agent": e.get("agent"),
                "tool_name": name,
                "status": "candidate_requires_semantic_review",
            })
        else:
            first[key] = e["event_id"]
    return duplicates


def evaluate_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate safe event metadata; unknown evidence must not become a pass."""
    starts = [e for e in events if e["kind"] == "evaluation_start"]
    ends = [e for e in events if e["kind"] == "evaluation_end"]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("trace requires exactly one evaluation_start and evaluation_end")
    start, end = starts[0], ends[0]

    # Reuse the Phase 0 pairing and tool-message causal evidence.
    probe = Phase0TraceProbe()
    probe.events = events
    observed = probe.coverage()
    pairing_names = ("graph_pairing", "llm_pairing", "tool_pairing")
    pairing_errors = [
        f"{kind}:{field}={count}"
        for kind in pairing_names
        for field, count in observed[kind].items()
        if count
    ]
    task_complete = (
        bool(end.get("finished"))
        and bool(end.get("rating_valid"))
        and bool(end.get("report_presence"))
        and all(end["report_presence"].values())
    )
    missing_reports = [
        key for key, value in end.get("report_presence", {}).items() if not value
    ]
    task_details = []
    if not end.get("finished"):
        task_details.append(f"graph_error:{end.get('error_type') or 'unknown'}")
    if not end.get("rating_valid"):
        task_details.append("rating_invalid_or_missing")
    task_details.extend(f"missing_report:{key}" for key in missing_reports)
    if not end.get("report_presence"):
        task_details.append("missing_report_evidence")

    link = observed["tool_call_linkage"]
    link_errors = [
        f"{field}:{link[field]}"
        for field in ("unmatched_requests", "unmatched_results", "unscoped_requests", "unscoped_results")
        if link[field]
    ]
    intents = [e for e in events if e["kind"] == "tool_intent" and not _is_structured_event(e)]
    structured_intents = [e for e in events if e["kind"] == "tool_intent" and _is_structured_event(e)]
    invalid = [
        e for e in intents
        if not e.get("authorized") or not e.get("schema_valid") or e.get("malformed")
    ]
    bad_dates = [e for e in intents if e.get("date_errors")]
    model_call_errors = [
        f"{e['event_id']}:{'unauthorized' if not e.get('authorized') else 'invalid_schema'}"
        for e in invalid
    ]
    model_call_errors.extend(
        f"{e['event_id']}:{','.join(e['date_errors'])}" for e in bad_dates
    )
    rules = {
        "evidence_completeness": _evidence_completeness(
            events, bool(end.get("finished")), observed,
        ),
        "task_completion": _check(
            "pass" if task_complete else "fail", task_details, [end["event_id"]]
        ),
        "lifecycle_pairing": _check(
            "fail" if pairing_errors else "pass", pairing_errors, []
        ),
        "tool_result_linkage": _check(
            "fail" if link_errors else ("pass" if link["requested"] else "not_applicable"),
            link_errors if link_errors else (["no_tool_requests"] if not link["requested"] else []),
            [e["event_id"] for e in events if e["kind"] == "llm_end"
             and any(not _is_structured_request(e, c) for c in e.get("tool_requests", []))]
            if link_errors else [],
        ),
        "structured_output_schema": _structured_schema_rule(structured_intents),
        "model_tool_intent": _check(
            "fail" if model_call_errors else ("pass" if intents else "not_applicable"),
            model_call_errors if model_call_errors else (["no_model_tool_intents"] if not intents else []),
            sorted({e["event_id"] for e in invalid + bad_dates}),
        ),
        "tool_round_budget": _budget(events, int(start["max_tool_rounds"])),
        "graph_route": (
            _node_order(
                events, list(start["selected_analysts"]),
                int(start.get("max_debate_rounds", 1)),
                int(start.get("max_risk_discuss_rounds", 1)),
            )
            if end.get("finished")
            else _check("not_applicable", ["graph_interrupted"], [])
        ),
    }
    candidates = _candidate_duplicates(events)
    statuses = Counter(v["status"] for v in rules.values())
    return {
        "run_id": start["evaluation_run_id"],
        "case_id": start["case_id"],
        "attempt_id": start["attempt_id"],
        "status": "fail" if statuses["fail"] else "pass",
        "metrics": {
            "llm_calls": observed["counts"].get("llm_start", 0),
            "tool_calls": observed["counts"].get("tool_start", 0),
            "tool_calls_reused": link.get("cached", 0),
            "tool_calls_blocked": link.get("blocked", 0),
            "tool_calls_requested": link["requested"],
            "structured_output_calls": len(structured_intents),
            "structured_output_schema_validated": sum(
                e.get("intent_kind") == "structured_output" and bool(e.get("schema_valid"))
                for e in structured_intents
            ),
            "candidate_duplicate_tool_calls": len(candidates),
        },
        "rules": rules,
        "candidate_duplicates": candidates,
        "coverage": {
            "counts": observed["counts"],
            "graph_pairing": observed["graph_pairing"],
            "llm_pairing": observed["llm_pairing"],
            "tool_pairing": observed["tool_pairing"],
            "tool_call_linkage": observed["tool_call_linkage"],
        },
    }
