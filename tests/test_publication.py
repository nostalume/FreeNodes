import hashlib
import json
import subprocess
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta

import pytest

import freenodes.publication as publication
from freenodes.capability import (
    DEFAULT_CAPABILITY_STANDARD,
    CapabilityRunReceipt,
    NodeCapabilityDecision,
)
from freenodes.profiles import OutputBundle, render_profiles
from freenodes.publication import (
    PublicationCapability,
    PublicationError,
    QualityHistory,
    QualityHistoryEntry,
    QualityHistoryGeneration,
    load_quality_history,
    render_publication_report,
    validate_bundle_output_parent,
    write_bundle,
    write_validated_bundle,
)
from tests.support import (
    ConsumerValidator,
    bundle,
    publish_bundle,
    sample_catalog,
    snapshot,
)

NOW = datetime(2026, 8, 29, 6, 0, tzinfo=UTC)


def fixture_capability(**overrides):
    fields = {
        "targets": DEFAULT_CAPABILITY_STANDARD.targets,
        "groups": DEFAULT_CAPABILITY_STANDARD.groups,
        "runner_vantage": "fixture-runner",
        "planned": 3,
        "attempted": 1,
        "capable": 1,
        "failed": 0,
        "inconclusive": 0,
        "accepted": 1,
        "termination": "time_budget",
    }
    fields.update(overrides)
    return PublicationCapability(**fields)


def test_private_validation_is_exclusive_and_receipted_without_secrets(tmp_path):
    catalog = sample_catalog(NOW)
    profiles = render_profiles(catalog)
    public = tmp_path / "nodes"
    public.mkdir()
    sentinel = public / "merged.yaml"
    sentinel.write_text("current public profile", encoding="utf-8")

    receipt = write_validated_bundle(
        catalog=catalog,
        bundle=profiles,
        output_parent=tmp_path / "validation-output",
        validator=ConsumerValidator(),
        now=NOW,
    )

    assert sentinel.read_text(encoding="utf-8") == "current public profile"
    assert receipt.status == "consumer_validated"
    raw_receipt = (receipt.output_dir / "validation-receipt.json").read_text(
        encoding="utf-8"
    )
    parsed = json.loads(raw_receipt)
    assert "must-not-leak" not in raw_receipt
    assert "hidden" not in raw_receipt
    assert (
        parsed["files"]["nodes/merged.yaml"]
        == hashlib.sha256(profiles.files["nodes/merged.yaml"]).hexdigest()
    )
    assert parsed["sources"][0]["published_on"] == "2026-08-29"


def test_private_bundle_rejects_path_traversal_before_writing(tmp_path):
    unsafe = OutputBundle.from_files(
        {"../escape.yaml": b"bad"},
        accepted_count=0,
        clash_count=0,
        uri_count=0,
        aggregate_files=(),
    )

    with pytest.raises(PublicationError, match="unsafe"):
        write_bundle(unsafe, tmp_path)

    assert not (tmp_path.parent / "escape.yaml").exists()


def test_validation_output_cannot_be_public_or_nested_under_it(tmp_path):
    public = tmp_path / "nodes"

    with pytest.raises(PublicationError, match="outside"):
        validate_bundle_output_parent(public, public)
    with pytest.raises(PublicationError, match="outside"):
        validate_bundle_output_parent(public / ".validation", public)

    assert (
        validate_bundle_output_parent(tmp_path / "validation", public)
        == (tmp_path / "validation").resolve()
    )


def test_promotion_validates_staging_and_writes_receipt_last(tmp_path):
    validator = ConsumerValidator()
    replacements: list[str] = []

    receipt = publish_bundle(
        bundle(),
        tmp_path,
        validator=validator,
        now=NOW,
        before_replace=lambda relative, index: replacements.append(relative),
    )

    assert receipt.status == "accepted"
    assert validator.calls and validator.calls[0] != tmp_path
    assert (tmp_path / "nodes" / "merged.yaml").read_text() == "proxies: [new]\n"
    assert replacements[-1] == "nodes/publication-receipt.json"
    persisted = json.loads((tmp_path / replacements[-1]).read_text())
    assert persisted["status"] == "accepted"
    assert persisted["managed_files"][-1] == "nodes/publication-receipt.json"


def test_publication_report_uses_redacted_receipt_accounting(tmp_path):
    publish_bundle(
        bundle(),
        tmp_path,
        validator=ConsumerValidator(),
        now=NOW,
        capability=fixture_capability(),
    )

    report = render_publication_report(tmp_path)
    persisted = json.loads(
        (tmp_path / "nodes" / "publication-receipt.json").read_text()
    )

    assert persisted["schema"] == 6
    assert "Published 1 of 1 unique eligible nodes" in report
    assert "Publication generation: 2026-08-29T06:00:00+00:00" in report
    assert "Sources: attempted 1" in report
    assert (
        "Capability (fixture-runner; groups: itch,pinterest 2/2, "
        "github,google,cloudflare 2/3): attempted 1 of 3; "
        "stopped because time_budget"
    ) in report
    assert "capable 1, failed 0, inconclusive 0, accepted 1" in report
    assert "Quality history: 0 entries across 0 generations" in report
    assert "quorum" not in report

    assert "Publication freshness: current" in render_publication_report(
        tmp_path,
        now=NOW,
        stale_after=timedelta(hours=12),
        expires_after=timedelta(hours=24),
    )
    assert "Publication freshness: stale" in render_publication_report(
        tmp_path,
        now=NOW + timedelta(hours=13),
        stale_after=timedelta(hours=12),
        expires_after=timedelta(hours=24),
    )
    assert "Publication freshness: expired" in render_publication_report(
        tmp_path,
        now=NOW + timedelta(hours=25),
        stale_after=timedelta(hours=12),
        expires_after=timedelta(hours=24),
    )

    legacy5 = json.loads(json.dumps(persisted))
    legacy5["schema"] = 5
    legacy5["capability"].pop("groups")
    legacy5["capability"]["quorum"] = 2
    admitted5 = publication.admit_publication_manifest_json(
        json.dumps(legacy5).encode()
    )
    assert isinstance(admitted5, publication.PublicationManifestV5)
    lines5 = "\n".join(admitted5.report_lines())
    assert "Capability (fixture-runner, quorum 2)" in lines5
    assert "attempted 1 of 3; stopped because time_budget" in lines5
    assert "Quality history: 0 entries across 0 generations" in lines5

    legacy4 = json.loads(json.dumps(legacy5))
    legacy4["schema"] = 4
    legacy4.pop("quality_history")
    admitted4 = publication.admit_publication_manifest_json(
        json.dumps(legacy4).encode()
    )
    assert isinstance(admitted4, publication.PublicationManifestV4)
    assert "quality" not in "\n".join(admitted4.report_lines()).casefold()

    legacy3 = json.loads(json.dumps(legacy4))
    legacy3["schema"] = 3
    legacy3["capability"].pop("planned")
    legacy3["capability"].pop("termination")
    admitted3 = publication.admit_publication_manifest_json(
        json.dumps(legacy3).encode()
    )
    assert isinstance(admitted3, publication.PublicationManifestV3)
    lines3 = "\n".join(admitted3.report_lines())
    assert "Capability (fixture-runner, quorum 2): attempted 1, capable 1" in lines3
    assert "quality" not in lines3.casefold()

    inconsistent = json.loads(json.dumps(persisted))
    inconsistent["capability"]["planned"] = 0
    with pytest.raises(ValueError, match="attempts exceed planned"):
        publication.admit_publication_manifest_json(json.dumps(inconsistent).encode())


def test_failure_before_commit_restores_every_live_byte(tmp_path):
    publish_bundle(bundle("old"), tmp_path, validator=ConsumerValidator(), now=NOW)
    before = snapshot(tmp_path)

    def fail_midway(relative: str, index: int):
        if index == 3:
            raise RuntimeError("injected replacement failure")

    with pytest.raises(PublicationError, match="apply failed"):
        publish_bundle(
            bundle("new"),
            tmp_path,
            validator=ConsumerValidator(),
            now=NOW,
            before_replace=fail_midway,
        )

    assert snapshot(tmp_path) == before


def test_only_explicit_previous_managed_files_are_removed(tmp_path):
    nodes = tmp_path / "nodes"
    nodes.mkdir()
    (nodes / "obsolete.yaml").write_text("old", encoding="utf-8")
    (nodes / "user-file.yaml").write_text("keep", encoding="utf-8")

    publish_bundle(
        bundle(),
        tmp_path,
        validator=ConsumerValidator(),
        now=NOW,
        previous_managed=("nodes/obsolete.yaml",),
    )

    assert not (nodes / "obsolete.yaml").exists()
    assert (nodes / "user-file.yaml").read_text() == "keep"


def test_validation_failure_and_empty_bundle_leave_public_tree_unchanged(tmp_path):
    (tmp_path / "sentinel").write_bytes(b"unchanged")
    before = snapshot(tmp_path)

    with pytest.raises(RuntimeError, match="consumer rejected"):
        publish_bundle(
            bundle(), tmp_path, validator=ConsumerValidator(fail=True), now=NOW
        )
    with pytest.raises(PublicationError, match="non-empty"):
        publish_bundle(
            OutputBundle.from_files(
                {}, accepted_count=0, clash_count=0, uri_count=0, aggregate_files=()
            ),
            tmp_path,
            validator=ConsumerValidator(),
            now=NOW,
        )

    assert snapshot(tmp_path) == before


def test_unsafe_bundle_path_is_rejected_before_writing(tmp_path):
    unsafe = OutputBundle.from_files(
        {"../escape": b"bad"},
        accepted_count=1,
        clash_count=1,
        uri_count=1,
        aggregate_files=(),
    )

    with pytest.raises(PublicationError, match="unsafe"):
        publish_bundle(unsafe, tmp_path, validator=ConsumerValidator(), now=NOW)

    assert not (tmp_path.parent / "escape").exists()


def test_partial_existing_receipt_cannot_authorize_deletion(tmp_path):
    nodes = tmp_path / "nodes"
    nodes.mkdir()
    obsolete = nodes / "obsolete.yaml"
    obsolete.write_bytes(b"keep")
    (nodes / "publication-receipt.json").write_text(
        json.dumps({"managed_files": ["nodes/obsolete.yaml"]}),
        encoding="utf-8",
    )

    with pytest.raises(PublicationError, match="existing publication receipt"):
        publish_bundle(bundle(), tmp_path, validator=ConsumerValidator(), now=NOW)

    assert obsolete.read_bytes() == b"keep"


def test_prepare_publication_copies_only_receipt_owned_files(tmp_path):
    repository = tmp_path / "repository"
    payload = tmp_path / "payload"
    publish_bundle(bundle(), repository, validator=ConsumerValidator(), now=NOW)
    receipt = repository / "nodes" / "publication-receipt.json"

    prepared = publication.prepare_publication(repository, payload)

    assert prepared.receipt_sha256 == hashlib.sha256(receipt.read_bytes()).hexdigest()
    assert {
        path.relative_to(payload).as_posix()
        for path in payload.rglob("*")
        if path.is_file()
    } == set(prepared.managed_files)
    assert (payload / "nodes" / "publication-receipt.json").read_bytes() == (
        receipt.read_bytes()
    )


def test_apply_publication_replaces_exact_snapshot_and_emits_pathspec(tmp_path):
    source = tmp_path / "source"
    payload = tmp_path / "payload"
    repository = tmp_path / "repository"
    obsolete = source / "nodes" / "obsolete.yaml"
    obsolete.parent.mkdir(parents=True)
    obsolete.write_bytes(b"obsolete")
    publish_bundle(
        bundle(),
        source,
        validator=ConsumerValidator(),
        now=NOW,
        previous_managed=("nodes/obsolete.yaml",),
    )
    prepared = publication.prepare_publication(source, payload)
    (repository / "nodes").mkdir(parents=True)
    (repository / "nodes" / "obsolete.yaml").write_bytes(b"old")
    (repository / "nodes" / "user.yaml").write_bytes(b"keep")
    pathspec = repository / ".git" / "publication-paths"

    applied = publication.apply_publication(
        payload,
        repository,
        expected_receipt_sha256=prepared.receipt_sha256,
        pathspec_output=pathspec,
    )

    assert applied.status == "applied"
    assert not (repository / "nodes" / "obsolete.yaml").exists()
    assert (repository / "nodes" / "user.yaml").read_bytes() == b"keep"
    assert (repository / "nodes" / "merged.yaml").read_bytes() == (
        source / "nodes" / "merged.yaml"
    ).read_bytes()
    assert pathspec.with_name(f"{pathspec.name}-managed").read_text(
        encoding="utf-8"
    ).splitlines() == sorted(prepared.managed_files)
    assert pathspec.with_name(f"{pathspec.name}-removed").read_text(
        encoding="utf-8"
    ).splitlines() == sorted(prepared.removed_files)


def test_git_staging_ignores_never_tracked_receipt_removals(tmp_path):
    source = tmp_path / "source"
    payload = tmp_path / "payload"
    repository = tmp_path / "repository"
    tracked = "nodes/obsolete.yaml"
    never_tracked = "nodes/datiya.txt"
    publish_bundle(
        bundle(),
        source,
        validator=ConsumerValidator(),
        now=NOW,
        previous_managed=(tracked, never_tracked),
    )
    prepared = publication.prepare_publication(source, payload)
    tracked_path = repository / tracked
    tracked_path.parent.mkdir(parents=True)
    tracked_path.write_bytes(b"legacy")
    (repository / ".gitignore").write_text("nodes/*.json\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=repository,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Publication Test"],
        cwd=repository,
        check=True,
    )
    subprocess.run(["git", "add", ".gitignore", tracked], cwd=repository, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=repository, check=True)
    pathspec = repository / ".git" / "publication-paths"

    publication.apply_publication(
        payload,
        repository,
        expected_receipt_sha256=prepared.receipt_sha256,
        pathspec_output=pathspec,
    )
    subprocess.run(
        [
            "git",
            "add",
            "-f",
            "--pathspec-from-file=.git/publication-paths-managed",
        ],
        cwd=repository,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "rm",
            "--cached",
            "--ignore-unmatch",
            "--pathspec-from-file=.git/publication-paths-removed",
        ],
        cwd=repository,
        check=True,
    )
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    assert tracked in staged
    assert never_tracked not in staged
    assert "nodes/publication-receipt.json" in staged


@pytest.mark.parametrize("defect", ("digest", "inventory", "receipt"))
def test_apply_publication_rejects_invalid_artifact_before_mutation(tmp_path, defect):
    source = tmp_path / "source"
    payload = tmp_path / "payload"
    repository = tmp_path / "repository"
    publish_bundle(bundle(), source, validator=ConsumerValidator(), now=NOW)
    prepared = publication.prepare_publication(source, payload)
    repository.mkdir()
    sentinel = repository / "sentinel"
    sentinel.write_bytes(b"unchanged")
    expected = prepared.receipt_sha256
    if defect == "digest":
        (payload / "nodes" / "merged.yaml").write_bytes(b"tampered")
    elif defect == "inventory":
        (payload / "extra").write_bytes(b"unexpected")
    else:
        expected = "0" * 64

    with pytest.raises(PublicationError, match=r"digest|inventory"):
        publication.apply_publication(
            payload,
            repository,
            expected_receipt_sha256=expected,
            pathspec_output=repository / ".git" / "publication-paths",
        )

    assert sentinel.read_bytes() == b"unchanged"
    assert not (repository / "nodes").exists()


def test_apply_publication_rolls_back_partial_replacement(tmp_path):
    old = tmp_path / "old"
    source = tmp_path / "source"
    payload = tmp_path / "payload"
    publish_bundle(bundle("old"), old, validator=ConsumerValidator(), now=NOW)
    publish_bundle(bundle("new"), source, validator=ConsumerValidator(), now=NOW)
    prepared = publication.prepare_publication(source, payload)
    before = snapshot(old)

    def fail_midway(relative: str, index: int):
        if index == 3:
            raise RuntimeError("injected apply failure")

    with pytest.raises(PublicationError, match="apply failed"):
        publication.apply_publication(
            payload,
            old,
            expected_receipt_sha256=prepared.receipt_sha256,
            pathspec_output=old / ".git" / "publication-paths",
            before_replace=fail_midway,
        )

    assert snapshot(old) == before


@pytest.mark.parametrize(
    "failure",
    ("consumer", "replace", "receipt", "transport_replace", "transport_receipt", None),
)
def test_history_promotes_with_receipt_or_rolls_back_with_snapshot(tmp_path, failure):
    live = tmp_path / "live"
    source = tmp_path / "source"
    payload = tmp_path / "payload"
    run = sample_catalog(NOW).receipt
    capability = PublicationCapability.from_run(
        run, DEFAULT_CAPABILITY_STANDARD, "fixture-runner"
    )
    old_history = QualityHistory.record(
        QualityHistory(),
        run,
        observed_at=NOW,
        accepted_fingerprints=run.accepted_fingerprints,
        node_limit=500,
    )
    new_history = QualityHistory.record(
        old_history,
        run,
        observed_at=NOW + timedelta(hours=4),
        accepted_fingerprints=run.accepted_fingerprints,
        node_limit=500,
    )
    publish_bundle(
        bundle("old"),
        live,
        validator=ConsumerValidator(),
        now=NOW,
        capability=capability,
        quality_history=old_history,
    )
    (live / "nodes" / "user.yaml").write_bytes(b"user-owned")
    before = snapshot(live)
    replacements = []

    def inject_failure(relative, index):
        replacements.append(relative)
        if (failure in ("replace", "transport_replace") and index == 3) or (
            failure in ("receipt", "transport_receipt")
            and relative == publication.RECEIPT_PATH
        ):
            raise RuntimeError("injected promotion failure")

    transport = failure is None or failure.startswith("transport_")
    expected_error = RuntimeError if failure == "consumer" else PublicationError
    message = "consumer rejected staging" if failure == "consumer" else "apply failed"
    with pytest.raises(expected_error, match=message) if failure else nullcontext():
        publish_bundle(
            bundle("new"),
            source if transport else live,
            validator=ConsumerValidator(fail=failure == "consumer"),
            now=NOW + timedelta(hours=4),
            capability=capability,
            quality_history=new_history,
            before_replace=None if transport else inject_failure,
        )
        if transport:
            prepared = publication.prepare_publication(source, payload)
            publication.apply_publication(
                payload,
                live,
                expected_receipt_sha256=prepared.receipt_sha256,
                pathspec_output=live / ".git" / "pathspec",
                before_replace=inject_failure,
            )

    if failure:
        assert snapshot(live) == before
        assert load_quality_history(live) == old_history
    else:
        assert load_quality_history(live) == new_history
        assert (live / "nodes" / "merged.yaml").read_bytes() == b"proxies: [new]\n"
        assert (live / "nodes" / "user.yaml").read_bytes() == b"user-owned"
        assert replacements[-1] == publication.RECEIPT_PATH
        assert "Publication freshness: current" in render_publication_report(
            live, now=NOW + timedelta(hours=4)
        )


def test_reapplying_identical_publication_is_a_no_change(tmp_path):
    source = tmp_path / "source"
    payload = tmp_path / "payload"
    repository = tmp_path / "repository"
    publish_bundle(bundle(), source, validator=ConsumerValidator(), now=NOW)
    prepared = publication.prepare_publication(source, payload)
    options = {
        "expected_receipt_sha256": prepared.receipt_sha256,
        "pathspec_output": repository / ".git" / "publication-paths",
    }
    publication.apply_publication(payload, repository, **options)
    before = snapshot(repository / "nodes")

    repeated = publication.apply_publication(payload, repository, **options)

    assert repeated.status == "no_change"
    assert snapshot(repository / "nodes") == before


def test_real_consumer_validated_history_survives_artifact_handoff(
    tmp_path, real_mihomo_path
):
    from freenodes.mihomo import MihomoValidator

    source = tmp_path / "source"
    payload = tmp_path / "payload"
    live = tmp_path / "live"
    catalog = sample_catalog(NOW)
    history = QualityHistory.record(
        QualityHistory(),
        catalog.receipt,
        observed_at=NOW,
        accepted_fingerprints=catalog.receipt.accepted_fingerprints,
        node_limit=500,
    )
    validator = MihomoValidator(real_mihomo_path)
    publish_bundle(
        render_profiles(catalog),
        source,
        validator=validator,
        now=NOW,
        capability=PublicationCapability.from_run(
            catalog.receipt, DEFAULT_CAPABILITY_STANDARD, "fixture-runner"
        ),
        quality_history=history,
    )
    prepared = publication.prepare_publication(source, payload)
    applied = publication.apply_publication(
        payload,
        live,
        expected_receipt_sha256=prepared.receipt_sha256,
        pathspec_output=live / ".git" / "pathspec",
    )

    assert applied.status == "applied"
    assert load_quality_history(live) == history
    assert snapshot(live / "nodes") == snapshot(source / "nodes")
    consumer = validator.validate_bundle(live)
    assert consumer.profiles and consumer.provider_profiles


def test_prepare_publication_rejects_unsafe_receipt_path(tmp_path):
    repository = tmp_path / "repository"
    publish_bundle(bundle(), repository, validator=ConsumerValidator(), now=NOW)
    receipt_path = repository / "nodes" / "publication-receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["files"]["../escape"] = hashlib.sha256(b"escape").hexdigest()
    receipt["managed_files"].insert(-1, "../escape")
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(PublicationError, match="unsafe"):
        publication.prepare_publication(repository, tmp_path / "payload")

    assert not (tmp_path / "payload").exists()


def test_quality_history_bounds_generations_and_skips_inconclusive():
    previous = QualityHistory(
        generations=(
            QualityHistoryGeneration(
                observed_at=NOW,
                entries=(
                    QualityHistoryEntry(
                        fingerprint="b",
                        outcome="failed",
                        consecutive_failures=1,
                    ),
                ),
            ),
        )
    )
    run = CapabilityRunReceipt(
        status="complete",
        planned=3,
        termination="candidates_exhausted",
        decisions=(
            NodeCapabilityDecision(
                fingerprint="a",
                status="capable",
                successful_targets=("github", "google"),
                target_delays=(("github", 20), ("google", 30)),
                reason="quorum",
            ),
            NodeCapabilityDecision(
                fingerprint="b",
                status="failed",
                failed_targets=("github", "google"),
                reason="target_failures",
            ),
            NodeCapabilityDecision(
                fingerprint="c",
                status="inconclusive",
                reason="incomplete_evidence",
            ),
        ),
        accepted_fingerprints=("a",),
    )

    updated = QualityHistory.record(
        previous,
        run,
        observed_at=NOW + timedelta(hours=4),
        accepted_fingerprints=run.accepted_fingerprints,
        node_limit=2,
    )

    assert len(updated.generations) == 2
    assert [entry.fingerprint for entry in updated.generations[0].entries] == ["a", "b"]
    assert updated.generations[0].entries[0].delay_ms == 20
    assert updated.generations[0].entries[1].consecutive_failures == 2
    assert all(entry.fingerprint != "c" for entry in updated.generations[0].entries)


def test_schema_six_receipt_starts_empty_quality_history(tmp_path):
    publish_bundle(
        bundle(),
        tmp_path,
        validator=ConsumerValidator(),
        now=NOW,
        capability=fixture_capability(),
    )

    persisted = json.loads(
        (tmp_path / "nodes" / "publication-receipt.json").read_text()
    )
    assert persisted["schema"] == 6
    assert load_quality_history(tmp_path).generations == ()


def test_v5_receipt_still_loads_quality_history(tmp_path):
    history = QualityHistory(
        generations=(
            QualityHistoryGeneration(
                observed_at=NOW,
                entries=(
                    QualityHistoryEntry(
                        fingerprint="a",
                        outcome="capable",
                        successful_targets=("github", "google"),
                        delay_ms=100,
                        consecutive_failures=0,
                    ),
                ),
            ),
        )
    )
    publish_bundle(
        bundle(),
        tmp_path,
        validator=ConsumerValidator(),
        now=NOW,
        capability=fixture_capability(),
        quality_history=history,
    )
    receipt_path = tmp_path / "nodes" / "publication-receipt.json"
    legacy = json.loads(receipt_path.read_text(encoding="utf-8"))
    legacy["schema"] = 5
    legacy["capability"].pop("groups")
    legacy["capability"]["quorum"] = 2
    receipt_path.write_text(json.dumps(legacy), encoding="utf-8")

    assert load_quality_history(tmp_path) == history
