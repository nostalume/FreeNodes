import asyncio
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
import pytest
import yaml

from freenodes.capability import (
    DEFAULT_CAPABILITY_STANDARD,
    CapabilityGroup,
    CapabilityPolicy,
    CapabilityStandard,
    CapabilityTarget,
    ProbeCandidate,
    ProbePlan,
    ProbePlanEntry,
    TargetObservation,
    rank_measured_capable,
)
from freenodes.nodes import AdmittedCatalog, ClashNode, NodeProvenance
from freenodes.probe import MihomoDelayProbe, MihomoProbeSession
from freenodes.proxies import admit_proxy

TARGET_URLS = {
    "github": "https://raw.example.test/project",
    "google": "https://google.example.test/204",
    "cloudflare": "https://cloudflare.example.test/204",
}
LEGACY_STANDARD = CapabilityStandard(
    targets=tuple(
        CapabilityTarget(
            id=target_id,
            url=url,
            expected_status=200 if target_id == "github" else 204,
        )
        for target_id, url in TARGET_URLS.items()
    ),
    groups=(
        CapabilityGroup(targets=("github", "google", "cloudflare"), min_success=2),
    ),
)


def endpoint_id(endpoint: str) -> str:
    return next(key for key, value in TARGET_URLS.items() if value == endpoint)


def verified_state(endpoint: str, delay: int) -> dict[str, Any]:
    return {"extra": {endpoint: {"alive": True, "history": [{"delay": delay}]}}}


class FixtureController:
    def __init__(self, *, delay=None, state=None):
        self.delay = delay or (lambda proxy, target, control: 5 if control else 20)
        self.state = state or (
            lambda proxy, endpoint, delay: verified_state(endpoint, delay)
        )
        self.control_observations = 0
        self.candidate_observations = 0
        self.control_calls = 0
        self.candidate_calls = 0
        self.candidate_targets: list[tuple[str, str]] = []
        self.last_target: dict[str, str] = {}
        self.last_delay: dict[str, int] = {}

    async def request(self, url: str, timeout: float) -> Any:
        if url.endswith("/version"):
            return {"version": "test"}
        parsed = urlsplit(url)
        parts = parsed.path.split("/")
        proxy = unquote(parts[2])
        control = proxy.startswith("CONTROL / ")
        if control:
            self.control_calls += 1
        else:
            self.candidate_calls += 1
        if len(parts) == 4:
            target = parse_qs(parsed.query)["url"][0]
            if control:
                self.control_observations += 1
            else:
                self.candidate_observations += 1
                self.candidate_targets.append((proxy, target))
            delay = self.delay(proxy, target, control)
            self.last_target[proxy] = target
            self.last_delay[proxy] = delay
            return {"delay": delay}
        endpoint = self.last_target[proxy]
        delay = self.last_delay[proxy]
        return self.state(proxy, endpoint, delay)


def http_status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "http://127.0.0.1:9090/proxies/x/delay")
    response = httpx.Response(code, request=request)
    return httpx.HTTPStatusError(f"HTTP {code}", request=request, response=response)


def node(index: int, name: str) -> ClashNode:
    return ClashNode(
        fingerprint=f"fingerprint-{index}",
        display_name=name,
        proxy=admit_proxy(
            {
                "name": "source name",
                "type": "ss",
                "server": f"node-{index}.example",
                "port": 10000 + index,
                "cipher": "aes-128-gcm",
                "password": "secret",
            }
        ),
        provenance=(
            NodeProvenance(
                authority="source-a",
                site="source-a",
                source_url="https://example.test/nodes",
                observed_at=datetime(2026, 1, 1, tzinfo=UTC),
                artifact_digest="a" * 64,
                item_index=index,
            ),
        ),
    )


def plan(*nodes: ClashNode) -> ProbePlan:
    return ProbePlan(
        entries=tuple(
            ProbePlanEntry(
                ordinal=index,
                node=item,
                sources=("source-a",),
                protocol=item.proxy.type,
            )
            for index, item in enumerate(nodes)
        )
    )


class FakeProcess:
    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


async def test_observation_encodes_identity_status_and_expected_response():
    calls: list[tuple[str, float]] = []
    endpoint = "https://target.test/204"

    async def request(url: str, timeout: float):
        calls.append((url, timeout))
        if "/delay?" in url:
            return {"delay": 23}
        return verified_state(endpoint, 23)

    observed = await MihomoDelayProbe(timeout_ms=4000).observe(
        "http://127.0.0.1:9090",
        ProbeCandidate(fingerprint="one", proxy_name="HK / premium?#"),
        endpoint,
        request,
        204,
    )

    delay_url, state_url = (url for url, _ in calls)
    parsed = urlsplit(delay_url)
    state_path = unquote(urlsplit(state_url).path)
    assert observed.status == "success" and observed.delay_ms == 23
    assert parsed.path.split("/")[2] == "HK%20%2F%20premium%3F%23"
    assert state_path == "/proxies/HK / premium?#"
    assert "?" not in state_url
    assert parse_qs(parsed.query) == {
        "url": [endpoint],
        "timeout": ["4000"],
        "expected": ["204"],
    }
    assert {timeout for _, timeout in calls} == {5}


@pytest.mark.parametrize(
    "state",
    (
        {},
        {"extra": {"https://other.test/": {"alive": True, "history": [{"delay": 10}]}}},
        {
            "extra": {
                "https://target.test/204": {"alive": False, "history": [{"delay": 10}]}
            }
        },
        {"extra": {"https://target.test/204": {"alive": True, "history": []}}},
        {
            "extra": {
                "https://target.test/204": {"alive": True, "history": [{"delay": 0}]}
            }
        },
        {
            "extra": {
                "https://target.test/204": {"alive": True, "history": [{"delay": True}]}
            }
        },
        {
            "extra": {
                "https://target.test/204": {"alive": True, "history": [{"delay": 12.5}]}
            }
        },
    ),
)
async def test_observation_requires_verified_expected_status_state(state):
    endpoint = "https://target.test/204"

    async def request(url: str, timeout: float):
        return {"delay": 10} if "/delay?" in url else state

    observed = await MihomoDelayProbe(timeout_ms=4000).observe(
        "http://127.0.0.1:9090",
        ProbeCandidate(fingerprint="one", proxy_name="one"),
        endpoint,
        request,
        204,
    )

    assert observed.status == "api_error"
    assert observed.diagnostic.code == "expected_mismatch"
    converted = TargetObservation.from_delay("github", observed)
    assert converted.status == "request_error"


@pytest.mark.parametrize(
    ("failure", "status", "code", "detail"),
    (
        (TimeoutError(), "timeout", "request_timeout", ""),
        (httpx.ReadTimeout("slow"), "timeout", "request_timeout", ""),
        (http_status_error(504), "timeout", "request_timeout", ""),
        (http_status_error(503), "api_error", "controller_http", "HTTP 503"),
        (
            httpx.ConnectError("refused"),
            "api_error",
            "controller_error",
            "ConnectError",
        ),
    ),
)
async def test_observation_classifies_timeouts_and_controller_failures(
    failure, status, code, detail
):
    async def request(url: str, timeout: float):
        raise failure

    observed = await MihomoDelayProbe(timeout_ms=4000).observe(
        "http://127.0.0.1:9090",
        ProbeCandidate(fingerprint="one", proxy_name="one"),
        "https://target.test/204",
        request,
        204,
    )

    assert observed.status == status
    assert observed.diagnostic.code == code
    assert observed.diagnostic.detail == detail


async def test_observation_rejects_invalid_payloads_and_propagates_cancellation():
    async def invalid_delay(url: str, timeout: float):
        return {"delay": "slow"}

    invalid = await MihomoDelayProbe().observe(
        "http://127.0.0.1:9090",
        ProbeCandidate(fingerprint="one", proxy_name="one"),
        "https://target.test/204",
        invalid_delay,
        204,
    )
    assert invalid.status == "api_error"
    assert invalid.diagnostic.code == "controller_payload"

    async def cancelled(url: str, timeout: float):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await MihomoDelayProbe().observe(
            "http://127.0.0.1:9090",
            ProbeCandidate(fingerprint="one", proxy_name="one"),
            "https://target.test/204",
            cancelled,
            204,
        )


async def test_wave_deadline_cancels_fixed_workers():
    started = 0

    async def request(url: str, timeout: float):
        nonlocal started
        started += 1
        await asyncio.Event().wait()

    probe = MihomoDelayProbe(concurrency=2)
    candidates = tuple(
        ProbeCandidate(fingerprint=str(index), proxy_name=str(index))
        for index in range(5)
    )
    evidence = await probe.probe_wave(
        "http://127.0.0.1:9090",
        candidates,
        "https://target.test",
        request,
        asyncio.get_running_loop().time() + 0.01,
        204,
    )

    assert started == 2
    assert {item.status for item in evidence.values()} == {"cancelled"}


async def test_session_adapts_to_yield_with_bounded_work_and_one_process(tmp_path):
    executable = tmp_path / "mihomo.exe"
    executable.write_bytes(b"fake")
    processes: list[FakeProcess] = []
    last_target: dict[str, str] = {}
    last_delay: dict[str, int] = {}
    active = maximum = direct_calls = candidate_calls = 0

    async def request(url: str, timeout: float):
        nonlocal active, maximum, direct_calls, candidate_calls
        if url.endswith("/version"):
            return {"version": "test"}
        parsed = urlsplit(url)
        parts = parsed.path.split("/")
        proxy = unquote(parts[2])
        control = proxy.startswith("CONTROL / ")
        if control:
            direct_calls += 1
        else:
            candidate_calls += 1
        if len(parts) == 4:
            target = parse_qs(parsed.query)["url"][0]
            last_target[proxy] = target
            if not control:
                active += 1
                maximum = max(maximum, active)
            try:
                await asyncio.sleep(0)
                if not control and int(proxy.removeprefix("node-")) % 3:
                    raise RuntimeError("fixture rejection")
                value = 5 if control else 20
                last_delay[proxy] = value
                return {"delay": value}
            finally:
                if not control:
                    active -= 1
        return verified_state(last_target[proxy], last_delay[proxy])

    session = MihomoProbeSession(
        executable,
        delay_probe=MihomoDelayProbe(request_json=request),
        process_factory=lambda command, **kwargs: (
            processes.append(FakeProcess()) or processes[-1]
        ),
        validate_config=lambda config, home: None,
    )
    nodes = tuple(node(index, f"node-{index}") for index in range(385))

    receipt = await session.probe_capabilities(
        plan(*nodes), LEGACY_STANDARD, CapabilityPolicy(max_published=100)
    )

    assert receipt.status == "complete"
    assert receipt.planned == 385
    assert receipt.attempted == 384
    assert receipt.termination == "target_reached"
    assert (
        receipt.accepted_fingerprints
        == tuple(
            item.fingerprint for item in nodes if int(item.display_name[5:]) % 3 == 0
        )[:100]
    )
    assert direct_calls == 36
    assert candidate_calls == 1024
    assert maximum <= 64
    assert len(processes) == 1 and processes[0].returncode == 0


@pytest.mark.parametrize("ranking, expected_attempts", ((False, 512), (True, 1012)))
async def test_ranking_pilot_measures_beyond_500_without_exceeding_pool(
    tmp_path, ranking, expected_attempts
):
    controller = FixtureController()
    process = FakeProcess()

    session = MihomoProbeSession(
        tmp_path / "mihomo.exe",
        delay_probe=MihomoDelayProbe(request_json=controller.request),
        process_factory=lambda *args, **kwargs: process,
        validate_config=lambda *args: None,
    )
    receipt = await session.probe_capabilities(
        plan(*(node(index, f"node-{index}") for index in range(1500))),
        LEGACY_STANDARD,
        CapabilityPolicy(rank_latency=ranking),
    )

    assert receipt.attempted == expected_attempts
    assert len(receipt.accepted_fingerprints) == 500
    assert receipt.planned == 1500
    assert receipt.termination == "target_reached"
    assert controller.candidate_calls == 4 * expected_attempts
    assert process.returncode == 0


@pytest.mark.parametrize(
    "count, expected, termination",
    ((2500, 2036, "target_reached"), (1600, 1600, "candidates_exhausted")),
)
async def test_ranking_reaches_coverage_before_bounded_extension(
    tmp_path, count, expected, termination
):
    process = FakeProcess()

    def delay(proxy: str, target: str, control: bool) -> int:
        if not control and int(proxy.removeprefix("node-")) % 3:
            raise RuntimeError("candidate failed")
        return 5 if control else 20

    controller = FixtureController(delay=delay)
    session = MihomoProbeSession(
        tmp_path / "mihomo.exe",
        delay_probe=MihomoDelayProbe(request_json=controller.request),
        process_factory=lambda *args, **kwargs: process,
        validate_config=lambda *args: None,
    )
    receipt = await session.probe_capabilities(
        plan(*(node(index, f"node-{index}") for index in range(count))),
        LEGACY_STANDARD,
        CapabilityPolicy(rank_latency=True),
    )
    assert receipt.planned == count
    assert receipt.attempted == expected
    assert len(receipt.accepted_fingerprints) == 500
    assert receipt.termination == termination
    assert process.returncode == 0


@pytest.mark.parametrize("ranking", (False, True))
async def test_invalid_controls_stop_candidates_and_preserve_diagnosis(
    tmp_path, ranking
):
    executable = tmp_path / "mihomo.exe"
    executable.write_bytes(b"fake")
    process = FakeProcess()

    def delay(proxy: str, target: str, control: bool) -> int:
        if endpoint_id(target) != "github":
            raise TimeoutError
        return 5 if control else 20

    controller = FixtureController(delay=delay)
    session = MihomoProbeSession(
        executable,
        delay_probe=MihomoDelayProbe(request_json=controller.request),
        process_factory=lambda command, **kwargs: process,
        validate_config=lambda config, home: None,
    )

    receipt = await session.probe_capabilities(
        plan(node(1, "one")), LEGACY_STANDARD, CapabilityPolicy(rank_latency=ranking)
    )

    assert receipt.status == "inconclusive"
    assert receipt.diagnostic.code == "control_unavailable"
    assert controller.candidate_observations == 0
    assert process.returncode == 0


@pytest.mark.parametrize("ranking", (False, True))
async def test_deadline_and_cancellation_reap_process_and_workers(tmp_path, ranking):
    executable = tmp_path / "mihomo.exe"
    executable.write_bytes(b"fake")

    async def exercise(cancel: bool):
        process = FakeProcess()
        started = asyncio.Event()
        last_target: dict[str, str] = {}
        last_delay: dict[str, int] = {}

        async def request(url: str, timeout: float):
            if url.endswith("/version"):
                return {"version": "test"}
            parsed = urlsplit(url)
            parts = parsed.path.split("/")
            proxy = unquote(parts[2])
            if len(parts) == 4:
                last_target[proxy] = parse_qs(parsed.query)["url"][0]
                if proxy.startswith("CONTROL / "):
                    last_delay[proxy] = 5
                    return {"delay": 5}
                if cancel or proxy == "node-128":
                    started.set()
                    await asyncio.Event().wait()
                last_delay[proxy] = 5
                return {"delay": 5}
            return verified_state(last_target[proxy], last_delay[proxy])

        session = MihomoProbeSession(
            executable,
            delay_probe=MihomoDelayProbe(
                request_json=request,
                deadline=30 if cancel else 0.2,
            ),
            process_factory=lambda command, **kwargs: process,
            validate_config=lambda config, home: None,
        )
        task = asyncio.create_task(
            session.probe_capabilities(
                plan(
                    *(node(index, f"node-{index}") for index in range(129))
                    if not cancel
                    else (node(1, "one"),)
                ),
                LEGACY_STANDARD,
                CapabilityPolicy(rank_latency=ranking),
            )
        )
        await started.wait()
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            receipt = await task
            assert receipt.status == "complete"
            assert receipt.planned == 129
            assert receipt.attempted == 128
            assert receipt.termination == "time_budget"
            assert receipt.deadline_reached is True
        assert process.returncode == 0

    await exercise(cancel=False)
    await exercise(cancel=True)


async def test_config_rejection_isolated_without_starting_extra_processes(tmp_path):
    executable = tmp_path / "mihomo.exe"
    executable.write_bytes(b"fake")

    def validate(config_path: Path, home: Path):
        content = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if any(proxy["name"] == "bad" for proxy in content["proxies"]):
            raise ValueError("rejected")

    controller = FixtureController()
    process = FakeProcess()
    session = MihomoProbeSession(
        executable,
        delay_probe=MihomoDelayProbe(request_json=controller.request),
        process_factory=lambda command, **kwargs: process,
        validate_config=validate,
    )

    receipt = await session.probe_capabilities(
        plan(node(1, "good"), node(2, "bad")),
        LEGACY_STANDARD,
        CapabilityPolicy(),
    )

    assert receipt.planned == receipt.attempted == 2
    assert receipt.termination == "candidates_exhausted"
    assert receipt.accepted_fingerprints == ("fingerprint-1",)
    assert [item.status for item in receipt.decisions] == ["capable", "failed"]
    assert receipt.decisions[1].reason == "config_rejected"
    assert process.returncode == 0


def target_url(standard: CapabilityStandard, target_id: str) -> str:
    return str(
        next(target.url for target in standard.targets if target.id == target_id)
    )


def make_session(tmp_path: Path, controller: FixtureController) -> MihomoProbeSession:
    executable = tmp_path / "mihomo.exe"
    executable.write_bytes(b"fake")
    process = FakeProcess()
    return MihomoProbeSession(
        executable,
        delay_probe=MihomoDelayProbe(request_json=controller.request),
        process_factory=lambda command, **kwargs: process,
        validate_config=lambda config, home: None,
    )


async def test_default_standard_probes_sites_then_baseline_and_stops_early(tmp_path):
    standard = DEFAULT_CAPABILITY_STANDARD
    controller = FixtureController()
    session = make_session(tmp_path, controller)

    receipt = await session.probe_capabilities(
        plan(node(1, "one")), standard, CapabilityPolicy()
    )

    assert receipt.status == "complete"
    assert receipt.accepted_fingerprints == ("fingerprint-1",)
    assert receipt.decisions[0].status == "capable"
    assert receipt.decisions[0].successful_targets == (
        "github",
        "google",
        "itch",
        "pinterest",
    )
    assert controller.candidate_targets == [
        ("one", target_url(standard, target_id))
        for target_id in ("itch", "pinterest", "github", "google")
    ]
    assert controller.control_observations == 10


async def test_expected_mismatch_counts_as_explicit_failure_and_stops_early(tmp_path):
    standard = DEFAULT_CAPABILITY_STANDARD
    itch = target_url(standard, "itch")

    def delay(proxy: str, target: str, control: bool) -> int:
        return 5 if control else 20

    def state(proxy: str, endpoint: str, delay: int):
        if proxy == "one" and endpoint == itch:
            return {"extra": {endpoint: {"alive": False, "history": [{"delay": 0}]}}}
        return verified_state(endpoint, delay)

    controller = FixtureController(delay=delay, state=state)
    session = make_session(tmp_path, controller)

    receipt = await session.probe_capabilities(
        plan(node(1, "one")), standard, CapabilityPolicy()
    )

    assert receipt.status == "complete"
    assert receipt.decisions[0].status == "failed"
    assert receipt.decisions[0].reason == "target_failures"
    assert receipt.decisions[0].failed_targets == ("itch",)
    assert receipt.decisions[0].successful_targets == ()
    assert controller.candidate_targets == [("one", itch)]


async def test_explicit_failure_and_timeout_continue_until_conclusive(tmp_path):
    standard = DEFAULT_CAPABILITY_STANDARD

    def delay(proxy: str, target: str, control: bool) -> int:
        if control:
            return 5
        target_id = next(
            item.id for item in standard.targets if str(item.url) == target
        )
        match target_id:
            case "github" | "cloudflare":
                raise RuntimeError("candidate rejected")
            case "google":
                raise TimeoutError
            case _:
                return 20

    controller = FixtureController(delay=delay)
    session = make_session(tmp_path, controller)

    receipt = await session.probe_capabilities(
        plan(node(1, "one")), standard, CapabilityPolicy()
    )

    assert receipt.status == "complete"
    assert receipt.decisions[0].status == "failed"
    assert receipt.decisions[0].reason == "target_failures"
    assert receipt.decisions[0].failed_targets == ("github", "cloudflare")
    assert controller.candidate_targets == [
        ("one", target_url(standard, target_id))
        for target_id in ("itch", "pinterest", "github", "google", "cloudflare")
    ]


async def test_single_closing_invalid_block_is_inconclusive_without_failing_run(
    tmp_path,
):
    controller = None

    def delay(proxy: str, target: str, control: bool) -> int:
        if control:
            if controller.control_observations in (5, 6):
                raise RuntimeError("closing control failed")
            return 5
        return 20

    controller = FixtureController(delay=delay)
    session = make_session(tmp_path, controller)
    nodes = tuple(node(index, f"node-{index}") for index in range(129))

    receipt = await session.probe_capabilities(
        plan(*nodes), LEGACY_STANDARD, CapabilityPolicy()
    )

    assert receipt.status == "complete"
    assert receipt.planned == receipt.attempted == 129
    assert receipt.termination == "candidates_exhausted"
    assert receipt.accepted_fingerprints == ("fingerprint-128",)
    assert [item.status for item in receipt.decisions[:128]] == ["inconclusive"] * 128
    first = receipt.decisions[0]
    assert first.reason == "invalid_control_window"
    assert first.failed_targets == ("google", "cloudflare")
    assert first.successful_targets == () and first.target_delays == ()
    assert receipt.decisions[128].status == "capable"
    assert [
        (item.target_id, item.opening, item.closing) for item in receipt.controls[:3]
    ] == [
        ("github", "success", "success"),
        ("google", "success", "failure"),
        ("cloudflare", "success", "failure"),
    ]
    assert all(
        item.opening == item.closing == "success" for item in receipt.controls[3:]
    )
    assert controller.candidate_observations == 128 * 2 + 2


async def test_two_consecutive_unverifiable_blocks_skip_candidates_and_stop(tmp_path):
    controller = None

    def delay(proxy: str, target: str, control: bool) -> int:
        if control:
            if controller.control_observations in (5, 6, 8, 9):
                raise RuntimeError("control failed")
            return 5
        return 20

    controller = FixtureController(delay=delay)
    session = make_session(tmp_path, controller)
    nodes = tuple(node(index, f"node-{index}") for index in range(256))

    receipt = await session.probe_capabilities(
        plan(*nodes), LEGACY_STANDARD, CapabilityPolicy()
    )

    assert receipt.status == "inconclusive"
    assert receipt.diagnostic.code == "control_unavailable"
    assert receipt.decisions == () and receipt.accepted_fingerprints == ()
    assert receipt.planned is None and receipt.termination is None
    assert {proxy for proxy, _ in controller.candidate_targets} == {
        f"node-{index}" for index in range(128)
    }
    assert controller.candidate_observations == 128 * 2
    assert len(receipt.controls) == 6
    assert [
        (item.target_id, item.opening, item.closing) for item in receipt.controls[3:]
    ] == [
        ("github", "success", "success"),
        ("google", "failure", "success"),
        ("cloudflare", "failure", "success"),
    ]


async def test_zero_verifiable_blocks_make_run_inconclusive_after_candidates(
    tmp_path,
):
    controller = None

    def delay(proxy: str, target: str, control: bool) -> int:
        if control:
            if controller.control_observations in (5, 6):
                raise RuntimeError("closing control failed")
            return 5
        return 20

    controller = FixtureController(delay=delay)
    session = make_session(tmp_path, controller)

    receipt = await session.probe_capabilities(
        plan(node(1, "one")), LEGACY_STANDARD, CapabilityPolicy()
    )

    assert receipt.status == "inconclusive"
    assert receipt.diagnostic.code == "control_unavailable"
    assert receipt.decisions == () and receipt.accepted_fingerprints == ()
    assert controller.candidate_observations == 2
    assert len(receipt.controls) == 3


NOW = datetime(2026, 9, 2, tzinfo=UTC)


async def test_real_process_proves_capability_and_releases_local_resources(
    real_mihomo_path,
):
    async def respond(reader, writer):
        try:
            await reader.readuntil(b"\r\n\r\n")
            await asyncio.sleep(0.01)
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK"
            )
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    proxy = await asyncio.start_server(respond, "0.0.0.0", 0)
    proxy_port = proxy.sockets[0].getsockname()[1]
    targets = tuple(
        CapabilityTarget(id=id_, url=url, expected_status=status)
        for id_, url, status in (
            ("github", f"http://127.0.0.2:{proxy_port}/github", 200),
            ("google", f"http://127.0.0.1:{proxy_port}/google", 200),
            ("cloudflare", f"http://127.0.0.3:{proxy_port}/cloudflare", 200),
        )
    )
    standard = CapabilityStandard(
        targets=targets,
        groups=(
            CapabilityGroup(targets=("github", "google", "cloudflare"), min_success=2),
        ),
    )
    node = ClashNode(
        fingerprint=f"{1:064x}",
        display_name="FIXTURE",
        proxy=admit_proxy({"name": "FIXTURE", "type": "direct"}),
        provenance=(
            NodeProvenance(
                authority="fixture",
                site="fixture",
                source_url="https://fixture.test/nodes",
                observed_at=NOW,
                artifact_digest=f"{11:064x}",
                item_index=1,
            ),
        ),
    )
    plan = ProbePlan(
        entries=(
            ProbePlanEntry(
                ordinal=0,
                node=node,
                sources=("fixture",),
                protocol=node.proxy.type,
            ),
        )
    )

    try:
        result = await MihomoProbeSession(real_mihomo_path).probe_capabilities(
            plan, standard, CapabilityPolicy()
        )
    finally:
        proxy.close()
        await proxy.wait_closed()

    assert result.status == "complete", result.model_dump()
    assert result.accepted_fingerprints == (node.fingerprint,), result.model_dump()
    assert result.decisions[0].status == "capable"


async def test_real_mihomo_latency_ranking_selects_faster_loopback_proxy(
    real_mihomo_path,
):
    async def respond(reader, writer, *, delay):
        try:
            header = await reader.readuntil(b"\r\n\r\n")
            if header.startswith(b"CONNECT "):
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                await writer.drain()
                await reader.readuntil(b"\r\n\r\n")
            await asyncio.sleep(delay)
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK"
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    servers = []
    try:
        for delay in (0.01, 0.2, 0.01):
            servers.append(
                await asyncio.start_server(
                    partial(respond, delay=delay),
                    "0.0.0.0" if not servers else "127.0.0.1",
                    0,
                )
            )
        target_port = servers[0].sockets[0].getsockname()[1]
        targets = tuple(
            CapabilityTarget(
                id=f"target-{index}",
                url=f"http://127.0.0.{index}:{target_port}/",
                expected_status=200,
            )
            for index in range(1, 4)
        )
        standard = CapabilityStandard(
            targets=targets,
            groups=(
                CapabilityGroup(
                    targets=("target-1", "target-2", "target-3"), min_success=2
                ),
            ),
        )
        nodes = tuple(
            node(index, f"node-{index}").model_copy(
                update={
                    "proxy": admit_proxy(
                        {
                            "name": f"node-{index}",
                            "type": "http",
                            "server": "127.0.0.1",
                            "port": server.sockets[0].getsockname()[1],
                        }
                    ),
                }
            )
            for index, server in enumerate(servers[1:], start=1)
        )
        policy = CapabilityPolicy(max_published=1, rank_latency=True)
        started = perf_counter()
        measured = await MihomoProbeSession(real_mihomo_path).probe_capabilities(
            plan(*nodes), standard, policy
        )
        selected, report = rank_measured_capable(
            AdmittedCatalog(nodes=nodes),
            measured,
            policy,
            elapsed_seconds=perf_counter() - started,
        )
    finally:
        for server in servers:
            server.close()
            await server.wait_closed()

    assert measured.status == "complete"
    assert measured.planned == measured.attempted == 2
    assert measured.accepted_fingerprints == (nodes[0].fingerprint,), (
        measured.model_dump()
    )
    assert selected.accepted_fingerprints == (nodes[1].fingerprint,)
    assert report.ranking_pool_complete is True
    assert report.selected_median_delay_ms < report.baseline_median_delay_ms
