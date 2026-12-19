from collections import Counter, defaultdict, deque
from collections.abc import Callable, Sequence
from ipaddress import ip_address
from statistics import median
from typing import Literal, Protocol, Self

from pydantic import Field, HttpUrl, model_validator

from freenodes.config import FrozenModel
from freenodes.nodes import (
    AdmittedCatalog,
    Node,
    ProbeableNode,
)

ProbeStatus = Literal["success", "timeout", "api_error", "process_error", "cancelled"]
CapabilityTermination = Literal["target_reached", "candidates_exhausted", "time_budget"]
CapabilityReason = Literal[
    "quorum",
    "invalid_control_window",
    "target_failures",
    "incomplete_evidence",
    "config_rejected",
]
ProbeFailureCode = Literal[
    "request_timeout",
    "controller_http",
    "controller_payload",
    "controller_error",
    "expected_mismatch",
    "run_deadline",
    "config_rejected",
    "process_start",
    "controller_start",
    "validation_budget",
    "control_unavailable",
]


class CapabilityTarget(FrozenModel):
    id: str = Field(min_length=1)
    url: HttpUrl
    expected_status: int = Field(ge=100, le=599, strict=True)

    @model_validator(mode="after")
    def require_secure_target(self) -> Self:
        host = self.url.host or ""
        try:
            loopback = ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost"
        if self.url.scheme != "https" and not loopback:
            raise ValueError("capability target must use HTTPS or loopback HTTP")
        return self

    @property
    def authority(self) -> str:
        if self.url.host is None:
            raise ValueError("capability target has no authority")
        return self.url.host


class TargetControlWindow(FrozenModel):
    target_id: str = Field(min_length=1)
    opening: Literal["success", "failure"]
    closing: Literal["success", "failure"]


class CapabilityGroup(FrozenModel):
    targets: tuple[str, ...] = Field(min_length=1, strict=False)
    min_success: int = Field(ge=1, strict=True)

    @model_validator(mode="after")
    def validate_group(self) -> Self:
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("capability group targets must be distinct")
        if self.min_success > len(self.targets):
            raise ValueError("capability group min_success is infeasible")
        return self


def _validate_registry(targets: Sequence[CapabilityTarget]) -> None:
    if len({target.id for target in targets}) != len(targets):
        raise ValueError("capability targets require distinct ids")
    if len({target.authority for target in targets}) != len(targets):
        raise ValueError("capability targets require distinct authorities")


def _admit_registry(
    targets: Sequence[CapabilityTarget], *, quorum: int
) -> tuple[CapabilityTarget, ...]:
    admitted = tuple(targets)
    if quorum < 1 or quorum > len(admitted):
        raise ValueError("capability quorum is infeasible")
    _validate_registry(admitted)
    return admitted


def _validate_standard(
    targets: Sequence[CapabilityTarget], groups: Sequence[CapabilityGroup]
) -> None:
    _validate_registry(targets)
    known = {target.id for target in targets}
    covered: set[str] = set()
    for group in groups:
        if not set(group.targets).issubset(known):
            raise ValueError("capability group references unknown targets")
        covered.update(group.targets)
    if covered != known:
        raise ValueError("capability standard must cover every target")


class CapabilityStandard(FrozenModel):
    targets: tuple[CapabilityTarget, ...] = Field(min_length=1, strict=False)
    groups: tuple[CapabilityGroup, ...] = Field(min_length=1, strict=False)

    @model_validator(mode="after")
    def validate_standard(self) -> Self:
        _validate_standard(self.targets, self.groups)
        return self

    @property
    def probe_order(self) -> tuple[str, ...]:
        ranked = sorted(
            self.groups, key=lambda group: len(group.targets) - group.min_success
        )
        return tuple(
            dict.fromkeys(
                target.id
                for group in ranked
                for target in self.targets
                if target.id in group.targets
            )
        )

    def verifiable(self, controls: Sequence[TargetControlWindow]) -> bool:
        valid = {
            item.target_id
            for item in controls
            if item.opening == item.closing == "success"
        }
        return all(
            len(valid.intersection(group.targets)) >= group.min_success
            for group in self.groups
        )


DEFAULT_CAPABILITY_STANDARD = CapabilityStandard(
    targets=(
        CapabilityTarget(
            id="github",
            url=HttpUrl(
                "https://raw.githubusercontent.com/nostalume/FreeNodes/main/AGENTS.md"
            ),
            expected_status=200,
        ),
        CapabilityTarget(
            id="google",
            url=HttpUrl("https://www.gstatic.com/generate_204"),
            expected_status=204,
        ),
        CapabilityTarget(
            id="cloudflare",
            url=HttpUrl("https://cp.cloudflare.com/generate_204"),
            expected_status=204,
        ),
        CapabilityTarget(
            id="itch",
            url=HttpUrl("https://itch.io/robots.txt"),
            expected_status=200,
        ),
        CapabilityTarget(
            id="pinterest",
            url=HttpUrl("https://www.pinterest.com/robots.txt"),
            expected_status=200,
        ),
    ),
    groups=(
        CapabilityGroup(targets=("itch", "pinterest"), min_success=2),
        CapabilityGroup(targets=("github", "google", "cloudflare"), min_success=2),
    ),
)


class ProbeCandidate(FrozenModel):
    fingerprint: str = Field(min_length=1)
    proxy_name: str = Field(min_length=1, repr=False)


class ProbePlanEntry(FrozenModel):
    ordinal: int = Field(ge=0, strict=True)
    node: ProbeableNode = Field(repr=False)
    sources: tuple[str, ...] = Field(min_length=1, strict=False)
    protocol: str


class ProbePlan(FrozenModel):
    candidate_ceiling: int = Field(default=4000, gt=0)
    full_probe_limit: int = Field(default=4000, gt=0, le=4000)
    entries: tuple[ProbePlanEntry, ...] = Field(default=(), strict=False)

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        ordinals = tuple(item.ordinal for item in self.entries)
        if ordinals != tuple(range(len(self.entries))):
            raise ValueError("probe plan ordinals must be contiguous")
        fingerprints = tuple(item.node.fingerprint for item in self.entries)
        if len(set(fingerprints)) != len(fingerprints):
            raise ValueError("probe plan fingerprints must be unique")
        if len(self.entries) > min(self.candidate_ceiling, self.full_probe_limit):
            raise ValueError("probe plan exceeds its admitted limit")
        return self

    @property
    def nodes(self) -> tuple[ProbeableNode, ...]:
        return tuple(item.node for item in self.entries)


class ProbeHistory(Protocol):
    def is_quarantined(self, fingerprint: str) -> bool: ...

    def preference_key(self, fingerprint: str) -> tuple[int, int, str]: ...


class ProbeDiagnostic(FrozenModel):
    code: ProbeFailureCode
    detail: str = Field(default="", max_length=200)


class DelayObservation(FrozenModel):
    endpoint: str
    status: ProbeStatus
    delay_ms: int | None = Field(default=None, ge=0, strict=True)
    diagnostic: ProbeDiagnostic | None = None

    @model_validator(mode="after")
    def validate_measurement(self) -> Self:
        if (self.status == "success") != (self.delay_ms is not None):
            raise ValueError("only successful observations carry delay evidence")
        if (self.status == "success") == (self.diagnostic is not None):
            raise ValueError("only failed observations carry a diagnostic")
        return self

    @classmethod
    def failed(
        cls,
        endpoint: str,
        status: ProbeStatus,
        code: ProbeFailureCode,
        detail: str = "",
    ) -> Self:
        return cls(
            endpoint=endpoint,
            status=status,
            diagnostic=ProbeDiagnostic(code=code, detail=detail[:200]),
        )


class TargetObservation(FrozenModel):
    target_id: str = Field(min_length=1)
    status: Literal["success", "timeout", "request_error", "cancelled"]
    delay_ms: int | None = Field(default=None, gt=0, strict=True)
    diagnostic: ProbeDiagnostic | None = None

    @model_validator(mode="after")
    def validate_measurement(self) -> Self:
        if (self.status == "success") != (self.delay_ms is not None):
            raise ValueError("only successful target observations carry delay")
        if (self.status == "success") == (self.diagnostic is not None):
            raise ValueError("only failed target observations carry a diagnostic")
        return self

    @classmethod
    def from_delay(cls, target_id: str, value: DelayObservation) -> Self:
        status = (
            value.status
            if value.status in {"success", "timeout", "cancelled"}
            else "request_error"
        )
        return cls(
            target_id=target_id,
            status=status,
            delay_ms=value.delay_ms,
            diagnostic=value.diagnostic,
        )


class CapabilityEvaluation(FrozenModel):
    status: Literal["capable", "failed", "inconclusive"]
    successful_targets: tuple[str, ...] = Field(default=(), strict=False)
    failed_targets: tuple[str, ...] = Field(default=(), strict=False)
    target_delays: tuple[tuple[str, int], ...] = Field(default=(), strict=False)
    reason: CapabilityReason


class NodeCapabilityDecision(CapabilityEvaluation):
    fingerprint: str = Field(min_length=1)


class CapabilityRunReceipt(FrozenModel):
    status: Literal["complete", "inconclusive"]
    planned: int | None = Field(default=None, ge=0, le=4000, strict=True)
    termination: CapabilityTermination | None = None
    decisions: tuple[NodeCapabilityDecision, ...] = Field(default=(), strict=False)
    accepted_fingerprints: tuple[str, ...] = Field(default=(), strict=False)
    controls: tuple[TargetControlWindow, ...] = Field(default=(), strict=False)
    deadline_reached: bool = False
    diagnostic: ProbeDiagnostic | None = None

    @model_validator(mode="after")
    def validate_completion(self) -> Self:
        if (self.status == "complete") == (self.diagnostic is not None):
            raise ValueError("only inconclusive capability runs carry a diagnostic")
        if self.status == "complete":
            if self.planned is None or self.termination is None:
                raise ValueError("complete capability runs require terminal evidence")
            if self.attempted > self.planned:
                raise ValueError("capability attempts exceed the plan")
            if (
                self.termination == "candidates_exhausted"
                and self.attempted != self.planned
            ):
                raise ValueError("exhausted capability runs must attempt the plan")
            if self.termination == "time_budget" and self.attempted >= self.planned:
                raise ValueError("time-budget stops require unattempted candidates")
        elif self.planned is not None or self.termination is not None:
            raise ValueError("inconclusive capability runs cannot claim termination")
        capable = set(self.capable_fingerprints)
        if not set(self.accepted_fingerprints).issubset(capable):
            raise ValueError("accepted fingerprints must be capable")
        if self.status == "inconclusive" and self.accepted_fingerprints:
            raise ValueError("inconclusive capability runs cannot accept nodes")
        return self

    @property
    def attempted(self) -> int:
        return len(self.decisions)

    @property
    def capable_fingerprints(self) -> tuple[str, ...]:
        return tuple(
            item.fingerprint for item in self.decisions if item.status == "capable"
        )


def _decision_counts(run: CapabilityRunReceipt) -> dict[str, int]:
    return {
        status: sum(item.status == status for item in run.decisions)
        for status in ("capable", "failed", "inconclusive")
    }


def _complete_run(
    run: CapabilityRunReceipt,
) -> tuple[int, CapabilityTermination, dict[str, int]]:
    if run.status != "complete" or run.planned is None or run.termination is None:
        raise ValueError("only complete capability runs can be published")
    return run.planned, run.termination, _decision_counts(run)


def _reconcile_counts(
    *,
    attempted: int,
    capable: int,
    failed: int,
    inconclusive: int,
    accepted: int,
) -> None:
    if attempted != capable + failed + inconclusive:
        raise ValueError("capability counts do not reconcile")
    if accepted > capable:
        raise ValueError("accepted capability count exceeds capable nodes")


def _reconcile_terminal(
    *,
    attempted: int,
    planned: int,
    termination: CapabilityTermination,
) -> None:
    if attempted > planned:
        raise ValueError("capability attempts exceed planned candidates")
    if termination == "candidates_exhausted" and attempted != planned:
        raise ValueError("exhausted capability evidence must attempt the plan")
    if termination == "time_budget" and attempted >= planned:
        raise ValueError("time-budget evidence requires unattempted candidates")


class CapabilityEvidenceV3(FrozenModel):
    targets: tuple[CapabilityTarget, ...] = Field(strict=False)
    quorum: Literal[2] = 2
    runner_vantage: str = Field(min_length=1)
    attempted: int = Field(ge=0, strict=True)
    capable: int = Field(ge=0, strict=True)
    failed: int = Field(ge=0, strict=True)
    inconclusive: int = Field(ge=0, strict=True)
    accepted: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def reconcile_counts(self) -> Self:
        _reconcile_counts(
            attempted=self.attempted,
            capable=self.capable,
            failed=self.failed,
            inconclusive=self.inconclusive,
            accepted=self.accepted,
        )
        return self


class CapabilityEvidence(CapabilityEvidenceV3):
    planned: int = Field(ge=0, le=4000, strict=True)
    termination: CapabilityTermination

    @classmethod
    def from_run(
        cls,
        run: CapabilityRunReceipt,
        targets: Sequence[CapabilityTarget],
        runner_vantage: str,
    ) -> Self:
        planned, termination, counts = _complete_run(run)
        return cls(
            targets=_admit_registry(targets, quorum=2),
            runner_vantage=runner_vantage,
            planned=planned,
            attempted=run.attempted,
            capable=counts["capable"],
            failed=counts["failed"],
            inconclusive=counts["inconclusive"],
            accepted=len(run.accepted_fingerprints),
            termination=termination,
        )

    @model_validator(mode="after")
    def reconcile_terminal_counts(self) -> Self:
        _reconcile_terminal(
            attempted=self.attempted,
            planned=self.planned,
            termination=self.termination,
        )
        return self


class StructuredCapabilityEvidence(FrozenModel):
    targets: tuple[CapabilityTarget, ...] = Field(min_length=1, strict=False)
    groups: tuple[CapabilityGroup, ...] = Field(min_length=1, strict=False)
    runner_vantage: str = Field(min_length=1)
    planned: int = Field(ge=0, le=4000, strict=True)
    attempted: int = Field(ge=0, strict=True)
    capable: int = Field(ge=0, strict=True)
    failed: int = Field(ge=0, strict=True)
    inconclusive: int = Field(ge=0, strict=True)
    accepted: int = Field(gt=0, strict=True)
    termination: CapabilityTermination

    @model_validator(mode="after")
    def reconcile_evidence(self) -> Self:
        _validate_standard(self.targets, self.groups)
        _reconcile_counts(
            attempted=self.attempted,
            capable=self.capable,
            failed=self.failed,
            inconclusive=self.inconclusive,
            accepted=self.accepted,
        )
        _reconcile_terminal(
            attempted=self.attempted,
            planned=self.planned,
            termination=self.termination,
        )
        return self

    @classmethod
    def from_run(
        cls,
        run: CapabilityRunReceipt,
        standard: CapabilityStandard,
        runner_vantage: str,
    ) -> Self:
        planned, termination, counts = _complete_run(run)
        return cls(
            targets=standard.targets,
            groups=standard.groups,
            runner_vantage=runner_vantage,
            planned=planned,
            attempted=run.attempted,
            capable=counts["capable"],
            failed=counts["failed"],
            inconclusive=counts["inconclusive"],
            accepted=len(run.accepted_fingerprints),
            termination=termination,
        )


class ValidatedProbeBatch(FrozenModel):
    nodes: tuple[ProbeableNode, ...] = Field(strict=False)
    failures: tuple[NodeCapabilityDecision, ...] = Field(strict=False)
    complete: bool = True


class CapabilityError(ValueError):
    pass


class CapabilityPolicy(FrozenModel):
    max_candidates: int = Field(default=4000, gt=0)
    max_full_probes: int = Field(default=4000, gt=0, le=4000)
    max_published: int = Field(default=500, gt=0)
    rank_latency: bool = False

    @property
    def extra_probe_limit(self) -> int:
        """Additional candidates after ordinary capable coverage is reached."""
        return self.max_published if self.rank_latency else 0

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.max_full_probes > self.max_candidates:
            raise ValueError("full probes exceed candidate ceiling")
        return self


def evaluate_capability(
    standard: CapabilityStandard,
    observations: Sequence[TargetObservation],
    controls: Sequence[TargetControlWindow],
) -> CapabilityEvaluation:
    windows = {item.target_id: item for item in controls}
    target_ids = tuple(target.id for target in standard.targets)
    if len(windows) != len(controls) or set(windows) != set(target_ids):
        raise CapabilityError("control windows must cover each target exactly once")
    measured = {item.target_id: item for item in observations}
    if len(measured) != len(observations) or not set(measured).issubset(windows):
        raise CapabilityError("duplicate or unknown target observation")
    valid = {
        target_id
        for target_id, item in windows.items()
        if item.opening == item.closing == "success"
    }
    invalid = tuple(target_id for target_id in target_ids if target_id not in valid)
    measured_status = {
        target_id: measured[target_id].status
        for target_id in valid
        if target_id in measured
    }
    successes = tuple(
        target_id
        for target_id in target_ids
        if measured_status.get(target_id) == "success"
    )
    failures = tuple(
        target_id
        for target_id in target_ids
        if measured_status.get(target_id) == "request_error"
    )
    delays = tuple(
        (target_id, delay)
        for target_id in successes
        if (delay := measured[target_id].delay_ms) is not None
    )
    group_states: list[bool | None] = []
    unverifiable = False
    for group in standard.groups:
        group_valid = tuple(
            target_id
            for target_id in target_ids
            if target_id in valid and target_id in group.targets
        )
        if len(group_valid) < group.min_success:
            unverifiable = True
            group_states.append(None)
            continue
        statuses = tuple(measured_status.get(target_id) for target_id in group_valid)
        group_successes = statuses.count("success")
        group_unknowns = sum(
            status not in ("success", "request_error") for status in statuses
        )
        if group_successes >= group.min_success:
            group_states.append(True)
        elif group_successes + group_unknowns < group.min_success:
            group_states.append(False)
        else:
            group_states.append(None)
    if any(state is False for state in group_states):
        return CapabilityEvaluation(
            status="failed",
            successful_targets=successes,
            failed_targets=failures,
            target_delays=delays,
            reason="target_failures",
        )
    if all(state is True for state in group_states):
        return CapabilityEvaluation(
            status="capable",
            successful_targets=successes,
            failed_targets=failures,
            target_delays=delays,
            reason="quorum",
        )
    if unverifiable:
        return CapabilityEvaluation(
            status="inconclusive",
            failed_targets=invalid,
            reason="invalid_control_window",
        )
    return CapabilityEvaluation(
        status="inconclusive",
        successful_targets=successes,
        failed_targets=failures,
        target_delays=delays,
        reason="incomplete_evidence",
    )


def classify_capability(
    fingerprint: str,
    observations: Sequence[TargetObservation],
    controls: Sequence[TargetControlWindow],
    *,
    standard: CapabilityStandard,
) -> NodeCapabilityDecision:
    evaluation = evaluate_capability(standard, observations, controls)
    return NodeCapabilityDecision(
        fingerprint=fingerprint,
        status=evaluation.status,
        successful_targets=evaluation.successful_targets,
        failed_targets=evaluation.failed_targets,
        target_delays=evaluation.target_delays,
        reason=evaluation.reason,
    )


class CapableCatalog(FrozenModel):
    admitted: AdmittedCatalog = Field(repr=False)
    receipt: CapabilityRunReceipt = Field(repr=False)
    nodes: tuple[ProbeableNode, ...] = Field(strict=False)

    @staticmethod
    def _selected(
        admitted: AdmittedCatalog,
        receipt: CapabilityRunReceipt,
    ) -> tuple[ProbeableNode, ...]:
        if receipt.status != "complete":
            raise CapabilityError("capability measurement is inconclusive")
        accepted = receipt.accepted_fingerprints
        indexed = {node.fingerprint: node for node in admitted.nodes}
        measured = tuple(item.fingerprint for item in receipt.decisions)
        if (
            len(set(measured)) != len(measured)
            or not set(measured).issubset(indexed)
            or len(set(accepted)) != len(accepted)
            or not set(accepted).issubset(indexed)
        ):
            raise CapabilityError("capability receipt does not belong to the catalog")
        selected: list[ProbeableNode] = []
        for fingerprint in accepted:
            node = indexed[fingerprint]
            match node.kind:
                case "uri":
                    raise CapabilityError("accepted node has no testable proxy")
                case "clash" | "dual":
                    selected.append(node)
        if not selected or not any(node.kind == "dual" for node in selected):
            raise CapabilityError("capable catalog requires Clash and URI projections")
        return tuple(selected)

    @model_validator(mode="after")
    def validate_measurement(self) -> Self:
        if self.nodes != self._selected(self.admitted, self.receipt):
            raise ValueError("capable nodes must exactly match the capability receipt")
        return self

    @classmethod
    def from_measurement(
        cls,
        admitted: AdmittedCatalog,
        receipt: CapabilityRunReceipt,
    ) -> Self:
        return cls(
            admitted=admitted,
            receipt=receipt,
            nodes=cls._selected(admitted, receipt),
        )


def _sources(node: Node) -> tuple[str, ...]:
    sites = tuple(sorted({item.site for item in node.provenance if item.site}))
    return sites or ("unknown",)


class ProbePlanner:
    def __init__(
        self,
        catalog: AdmittedCatalog,
        policy: CapabilityPolicy,
        history: ProbeHistory | None = None,
        *,
        preference_key: Callable[[str], tuple[int, float, str]] | None = None,
    ):
        self.catalog = catalog
        self.policy = policy
        self.history = history
        self.preference_key = preference_key or (
            history.preference_key if history is not None else lambda fp: (0, 0, fp)
        )

    def plan(self) -> ProbePlan:
        grouped, memberships = self._group()
        selected = self._select(self._queues(grouped))
        return ProbePlan(
            candidate_ceiling=self.policy.max_candidates,
            full_probe_limit=self.policy.max_full_probes,
            entries=tuple(
                ProbePlanEntry(
                    ordinal=index,
                    node=node,
                    sources=memberships[node.fingerprint],
                    protocol=node.proxy.type,
                )
                for index, node in enumerate(self._unique_names(selected))
            ),
        )

    def _group(
        self,
    ) -> tuple[
        dict[str, dict[str, list[ProbeableNode]]],
        dict[str, tuple[str, ...]],
    ]:
        grouped: dict[str, dict[str, list[ProbeableNode]]] = defaultdict(
            lambda: defaultdict(list)
        )
        memberships: dict[str, tuple[str, ...]] = {}
        for node in self.catalog.clash_nodes:
            if self.history is not None and self.history.is_quarantined(
                node.fingerprint
            ):
                continue
            sources = _sources(node)
            grouped[sources[0]][node.proxy.type].append(node)
            memberships[node.fingerprint] = sources
        return grouped, memberships

    def _queues(
        self,
        grouped: dict[str, dict[str, list[ProbeableNode]]],
    ) -> dict[str, deque[ProbeableNode]]:
        queues: dict[str, deque[ProbeableNode]] = {}
        for source, protocols in grouped.items():
            buckets = {
                protocol: deque(
                    sorted(
                        nodes,
                        key=lambda node: self.preference_key(node.fingerprint),
                    )
                )
                for protocol, nodes in protocols.items()
            }
            ordered = deque[ProbeableNode]()
            while buckets:
                for protocol in sorted(buckets):
                    ordered.append(buckets[protocol].popleft())
                    if not buckets[protocol]:
                        del buckets[protocol]
            queues[source] = ordered
        return queues

    def _select(
        self,
        queues: dict[str, deque[ProbeableNode]],
    ) -> list[ProbeableNode]:
        selected: list[ProbeableNode] = []
        sources = sorted(queues)
        limit = min(self.policy.max_candidates, self.policy.max_full_probes)
        while sources and len(selected) < limit:
            for source in sources:
                if len(selected) == limit:
                    break
                selected.append(queues[source].popleft())
            sources = [source for source in sources if queues[source]]
        return selected

    @staticmethod
    def _unique_names(selected: list[ProbeableNode]) -> list[ProbeableNode]:
        used: set[str] = set()
        for index, node in enumerate(selected):
            if node.display_name in used:
                selected[index] = node.model_copy(
                    update={
                        "display_name": f"{node.display_name} · {node.fingerprint[:8]}"
                    }
                )
            used.add(selected[index].display_name)
        return selected


def plan_probe_candidates(
    catalog: AdmittedCatalog,
    policy: CapabilityPolicy,
    history: ProbeHistory | None = None,
) -> ProbePlan:
    return ProbePlanner(catalog, policy, history).plan()


class LatencyRankingReport(FrozenModel):
    measurement: CapabilityRunReceipt
    elapsed_seconds: float = Field(ge=0)
    ranking_pool_complete: bool
    selection: Literal[
        "ranked", "incomplete_pool", "coverage_regression", "no_improvement"
    ]
    baseline_fingerprints: tuple[str, ...] = Field(strict=False)
    selected_fingerprints: tuple[str, ...] = Field(strict=False)
    baseline_median_delay_ms: float | None
    selected_median_delay_ms: float | None
    source_counts: dict[str, tuple[int, int]]
    protocol_counts: dict[str, tuple[int, int]]


def rank_measured_capable(
    admitted: AdmittedCatalog,
    run: CapabilityRunReceipt,
    policy: CapabilityPolicy,
    *,
    history: ProbeHistory | None = None,
    elapsed_seconds: float,
) -> tuple[CapabilityRunReceipt, LatencyRankingReport]:
    """Keep first-capable unless a completed extension safely improves selection."""
    if run.status != "complete":
        raise CapabilityError("latency ranking requires a complete measurement")
    indexed = {node.fingerprint: node for node in admitted.clash_nodes}
    measured = tuple(item.fingerprint for item in run.decisions)
    if len(set(measured)) != len(measured) or not set(measured).issubset(indexed):
        raise CapabilityError("latency measurement does not belong to the catalog")
    baseline = run.accepted_fingerprints
    delays = {
        item.fingerprint: median(delay for _target, delay in item.target_delays)
        if item.target_delays
        else float("inf")
        for item in run.decisions
        if item.status == "capable"
    }
    complete = (
        run.termination in ("target_reached", "candidates_exhausted")
        and not run.deadline_reached
    )
    selected = baseline
    selection = "incomplete_pool"
    if complete:
        capable = AdmittedCatalog(
            nodes=tuple(node for node in admitted.nodes if node.fingerprint in delays)
        )
        selection_policy = policy.model_copy(
            update={
                "max_full_probes": min(policy.max_full_probes, policy.max_published),
            }
        )
        ranked = ProbePlanner(
            capable,
            selection_policy,
            preference_key=lambda fp: (
                history.preference_key(fp)[0] if history is not None else 0,
                delays[fp],
                fp,
            ),
        ).plan()
        selected = tuple(entry.node.fingerprint for entry in ranked.entries)

    def median_delay(fingerprints: tuple[str, ...]) -> float | None:
        values = [delays[fp] for fp in fingerprints if delays[fp] != float("inf")]
        return float(median(values)) if values else None

    def coverage(key: Callable[[ProbeableNode], str]) -> dict[str, tuple[int, int]]:
        before = Counter(key(indexed[fp]) for fp in baseline)
        after = Counter(key(indexed[fp]) for fp in selected)
        return {
            name: (before[name], after[name])
            for name in sorted(before.keys() | after.keys())
        }

    if complete:
        before = median_delay(baseline)
        after = median_delay(selected)
        if len(selected) != len(baseline) or any(
            original > 0 and current == 0
            for counts in (
                coverage(lambda node: _sources(node)[0]),
                coverage(lambda node: node.proxy.type),
            )
            for original, current in counts.values()
        ):
            selection = "coverage_regression"
        elif before is None or after is None or after >= before:
            selection = "no_improvement"
        else:
            selection = "ranked"
        if selection != "ranked":
            selected = baseline

    return run.model_copy(
        update={"accepted_fingerprints": selected}
    ), LatencyRankingReport(
        measurement=run,
        elapsed_seconds=elapsed_seconds,
        ranking_pool_complete=complete,
        selection=selection,
        baseline_fingerprints=baseline,
        selected_fingerprints=selected,
        baseline_median_delay_ms=median_delay(baseline),
        selected_median_delay_ms=median_delay(selected),
        source_counts=coverage(lambda node: _sources(node)[0]),
        protocol_counts=coverage(lambda node: node.proxy.type),
    )
