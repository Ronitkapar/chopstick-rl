"""Validation for the results/claims policy, results index, and README claims."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[3]
RESULTS_POLICY_PATH = ROOT / "docs" / "RESULTS.md"
BENCHMARK_PROTOCOL_PATH = ROOT / "docs" / "BENCHMARK_PROTOCOL.md"
RESULTS_INDEX_PATH = ROOT / "docs" / "results" / "index.yaml"
README_PATH = ROOT / "README.md"
PR_TEMPLATE_PATH = ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"

EVIDENCE_LEVELS = ("smoke", "preliminary", "reportable", "strong")
README_ELIGIBLE_LEVELS = frozenset({"reportable", "strong"})
VALID_README_STATUSES = frozenset({"no_unity_results_claimed", "published_results_indexed"})
REQUIRED_ENTRY_FIELDS = (
    "id",
    "title",
    "claim_summary",
    "evidence_level",
    "use_mock",
    "code_revision",
    "config_hash",
    "seeds",
    "environment_version",
    "hardware",
    "run_manifests",
    "checkpoint_hashes",
    "command",
    "figures",
)
REQUIRED_RUN_MANIFEST_ARTIFACTS = frozenset(
    {
        "run_metadata.json",
        "summary.json",
        "config.yaml",
        "comparison_summary.json",
    }
)
BENCHMARK_PLOT_FILENAMES = frozenset(
    {
        "reward_vs_steps.png",
        "success_vs_steps.png",
        "catch_accuracy.png",
        "algorithm_summary.png",
    }
)

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
RESULT_MARKER_RE = re.compile(r"<!--\s*result:\s*([a-z0-9][a-z0-9_-]*)\s*-->")
IMAGE_REF_RE = re.compile(
    r"!\[[^\]]*\]\(([^)]+)\)|<img\b[^>]*\bsrc=[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)
METRIC_CLAIM_ROW_RE = re.compile(
    r"^\|[^|\n]*(?:catch success|success rate|mean return|episode return)[^|\n]*\|"
    r"[^|\n]*\d+(?:\.\d+)?\s*%?[^|\n]*\|",
    re.IGNORECASE | re.MULTILINE,
)


def _is_url(value: str) -> bool:
    return value.startswith(("https://", "http://"))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_artifact_ref(ref: Any, label: str, root: Path, errors: list[str]) -> str | None:
    if isinstance(ref, str):
        target = ref.strip()
    elif isinstance(ref, dict):
        raw_target = ref.get("path") or ref.get("url")
        if not isinstance(raw_target, str) or not raw_target.strip():
            errors.append(f"{label}: artifact object must include a non-empty 'path' or 'url'")
            return None
        target = raw_target.strip()
        if "sha256" in ref and not (
            isinstance(ref["sha256"], str) and SHA256_RE.match(ref["sha256"])
        ):
            errors.append(f"{label}: invalid sha256 digest")
    else:
        errors.append(f"{label}: artifact reference must be a string or mapping")
        return None

    if not target:
        errors.append(f"{label}: artifact reference cannot be empty")
        return None
    if _is_url(target):
        return target
    normalized = target.lstrip("./")
    if normalized.startswith("experiments/results/"):
        errors.append(f"{label}: tracked artifacts must not live under experiments/results/")
        return None
    if not (root / normalized).is_file():
        errors.append(f"{label}: local artifact not found: {normalized}")
        return None
    return normalized


def _artifact_basename(target: str) -> str:
    if _is_url(target):
        return PurePosixPath(urlparse(target).path).name
    return Path(target).name


def _collect_manifest_artifacts(
    manifest: Any, label: str, root: Path, errors: list[str]
) -> set[str]:
    target = _validate_artifact_ref(manifest, label, root, errors)
    if target is None:
        return set()

    covered: set[str] = set()
    basename = _artifact_basename(target)
    if basename in REQUIRED_RUN_MANIFEST_ARTIFACTS:
        covered.add(basename)

    if isinstance(manifest, dict):
        if "kind" in manifest:
            kind = manifest["kind"]
            if not isinstance(kind, str) or kind not in REQUIRED_RUN_MANIFEST_ARTIFACTS:
                errors.append(
                    f"{label}: 'kind' must be one of {sorted(REQUIRED_RUN_MANIFEST_ARTIFACTS)}"
                )
            else:
                covered.add(kind)
        if "contains" in manifest:
            contains = manifest["contains"]
            if (
                not isinstance(contains, list)
                or not contains
                or not all(isinstance(item, str) and item.strip() for item in contains)
            ):
                errors.append(f"{label}: 'contains' must be a non-empty list of artifact names")
            else:
                if "sha256" not in manifest:
                    errors.append(
                        f"{label}: manifest bundle declaring 'contains' requires a 'sha256' digest"
                    )
                for item in contains:
                    if item in REQUIRED_RUN_MANIFEST_ARTIFACTS:
                        covered.add(item)
    return covered


def _validate_entry(entry: Any, index: int, seen_ids: set[str], root: Path) -> list[str]:
    errors: list[str] = []
    prefix = f"results[{index}]"
    if not isinstance(entry, dict):
        return [f"{prefix}: entry must be a mapping"]

    for field in REQUIRED_ENTRY_FIELDS:
        if field not in entry:
            errors.append(f"{prefix}: missing required field '{field}'")

    entry_id = entry.get("id")
    if not isinstance(entry_id, str) or not SLUG_RE.match(entry_id):
        errors.append(f"{prefix}: 'id' must be a lowercase slug")
    else:
        prefix = f"results[{entry_id}]"
        if entry_id in seen_ids:
            errors.append(f"{prefix}: duplicate entry id")
        seen_ids.add(entry_id)

    for text_field in ("title", "claim_summary"):
        value = entry.get(text_field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{prefix}: '{text_field}' must be a non-empty string")

    level = entry.get("evidence_level")
    if level not in EVIDENCE_LEVELS:
        errors.append(f"{prefix}: 'evidence_level' must be one of {EVIDENCE_LEVELS}")

    use_mock = entry.get("use_mock")
    if not isinstance(use_mock, bool):
        errors.append(f"{prefix}: 'use_mock' must be a boolean")
    elif level in ("preliminary", "reportable", "strong") and use_mock:
        errors.append(f"{prefix}: '{level}' results must have use_mock: false")

    code_rev = entry.get("code_revision")
    if not isinstance(code_rev, str) or not GIT_SHA_RE.match(code_rev):
        errors.append(f"{prefix}: 'code_revision' must be a 40-char lowercase git SHA")

    cfg_hash = entry.get("config_hash")
    if not isinstance(cfg_hash, str) or not SHA256_RE.match(cfg_hash):
        errors.append(f"{prefix}: 'config_hash' must be a 64-char lowercase SHA-256 hex digest")

    seeds = entry.get("seeds")
    eval_seeds: list[int] = []
    if not isinstance(seeds, dict):
        errors.append(f"{prefix}: 'seeds' must be a mapping")
    else:
        train_seeds = seeds.get("train")
        raw_eval_seeds = seeds.get("eval_held_out")
        episodes_per_seed = seeds.get("train_episodes_per_seed")

        train_valid = isinstance(train_seeds, list) and all(_is_int(s) for s in train_seeds)
        eval_valid = isinstance(raw_eval_seeds, list) and all(_is_int(s) for s in raw_eval_seeds)
        if not train_valid:
            errors.append(f"{prefix}: 'seeds.train' must be a list of integers")
        if not eval_valid:
            errors.append(f"{prefix}: 'seeds.eval_held_out' must be a list of integers")
        else:
            eval_seeds = list(raw_eval_seeds)
            if len(set(eval_seeds)) != len(eval_seeds):
                errors.append(f"{prefix}: 'seeds.eval_held_out' must not contain duplicates")
        if not _is_int(episodes_per_seed) or episodes_per_seed <= 0:
            errors.append(f"{prefix}: 'seeds.train_episodes_per_seed' must be a positive integer")

        if level in README_ELIGIBLE_LEVELS and train_valid and eval_valid:
            if len(train_seeds) < 3:
                errors.append(f"{prefix}: '{level}' results require at least 3 training seeds")
            if len(set(train_seeds)) != len(train_seeds):
                errors.append(f"{prefix}: 'seeds.train' must not contain duplicates")
            if not eval_seeds:
                errors.append(f"{prefix}: '{level}' results require non-empty held-out eval seeds")
            if _is_int(episodes_per_seed) and episodes_per_seed > 0:
                train_episode_seeds = {
                    base + ep for base in train_seeds for ep in range(episodes_per_seed)
                }
                overlap = train_episode_seeds.intersection(eval_seeds)
                if overlap:
                    errors.append(
                        f"{prefix}: held-out eval seeds overlap training episode seeds: "
                        f"{sorted(overlap)[:5]}"
                    )

    env_ver = entry.get("environment_version")
    if not isinstance(env_ver, dict):
        errors.append(f"{prefix}: 'environment_version' must be a mapping")
    else:
        if not isinstance(env_ver.get("unity"), str) or not env_ver["unity"].strip():
            errors.append(f"{prefix}: 'environment_version.unity' must be a non-empty string")
        if not _is_int(env_ver.get("observation_version")):
            errors.append(f"{prefix}: 'environment_version.observation_version' must be an int")
        if not isinstance(env_ver.get("chopstick_rl"), str) or not env_ver["chopstick_rl"].strip():
            errors.append(
                f"{prefix}: 'environment_version.chopstick_rl' must be a non-empty string"
            )

    hardware = entry.get("hardware")
    if not isinstance(hardware, dict):
        errors.append(f"{prefix}: 'hardware' must be a mapping")
    else:
        for hw_key in ("cpu", "gpu", "os"):
            val = hardware.get(hw_key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{prefix}: 'hardware.{hw_key}' must be a non-empty string")
        wall = hardware.get("wall_clock_seconds")
        if not isinstance(wall, (int, float)) or isinstance(wall, bool) or wall <= 0:
            errors.append(f"{prefix}: 'hardware.wall_clock_seconds' must be a positive number")

    manifests = entry.get("run_manifests")
    if not isinstance(manifests, list) or not manifests:
        errors.append(f"{prefix}: 'run_manifests' must be a non-empty list")
    else:
        covered_artifacts: set[str] = set()
        for idx, manifest in enumerate(manifests):
            covered_artifacts.update(
                _collect_manifest_artifacts(
                    manifest, f"{prefix}.run_manifests[{idx}]", root, errors
                )
            )
        if level in README_ELIGIBLE_LEVELS:
            missing_artifacts = sorted(REQUIRED_RUN_MANIFEST_ARTIFACTS - covered_artifacts)
            if missing_artifacts:
                errors.append(
                    f"{prefix}: '{level}' results must cover required run_manifests artifacts: "
                    f"{', '.join(missing_artifacts)}"
                )

    ckpt_hashes = entry.get("checkpoint_hashes")
    if not isinstance(ckpt_hashes, dict):
        errors.append(f"{prefix}: 'checkpoint_hashes' must be a mapping")
    else:
        if level in README_ELIGIBLE_LEVELS and not ckpt_hashes:
            errors.append(f"{prefix}: '{level}' results require non-empty 'checkpoint_hashes'")
        for ckpt_name, digest in ckpt_hashes.items():
            if not isinstance(ckpt_name, str) or not ckpt_name.strip():
                errors.append(f"{prefix}: checkpoint name must be a non-empty string")
            if not isinstance(digest, str) or not SHA256_RE.match(digest):
                errors.append(f"{prefix}: invalid SHA-256 hash for checkpoint '{ckpt_name}'")

    command = entry.get("command")
    if isinstance(command, str):
        if not command.strip():
            errors.append(f"{prefix}: 'command' must be non-empty")
    elif isinstance(command, list):
        if not command or not all(isinstance(cmd, str) and cmd.strip() for cmd in command):
            errors.append(f"{prefix}: 'command' list must contain non-empty strings")
    else:
        errors.append(f"{prefix}: 'command' must be a string or list of strings")

    figures = entry.get("figures")
    if not isinstance(figures, list):
        errors.append(f"{prefix}: 'figures' must be a list")
    else:
        for idx, fig in enumerate(figures):
            _validate_artifact_ref(fig, f"{prefix}.figures[{idx}]", root, errors)

    if level in README_ELIGIBLE_LEVELS:
        pid = entry.get("pid_baseline")
        if not isinstance(pid, dict):
            errors.append(f"{prefix}: '{level}' results require 'pid_baseline' metadata")
        else:
            if pid.get("use_mock") is not False:
                errors.append(f"{prefix}: 'pid_baseline.use_mock' must be false")
            pid_seed = pid.get("seed")
            pid_episodes = pid.get("episodes")
            if not _is_int(pid_seed) or not _is_int(pid_episodes) or pid_episodes <= 0:
                errors.append(f"{prefix}: 'pid_baseline' requires integer seed and episodes > 0")
            elif eval_seeds:
                pid_eval_set = {pid_seed + i for i in range(pid_episodes)}
                if pid_eval_set != set(eval_seeds) or pid_episodes != len(eval_seeds):
                    errors.append(
                        f"{prefix}: 'pid_baseline' seeds must match 'seeds.eval_held_out'"
                    )
            _validate_artifact_ref(
                pid.get("manifest"), f"{prefix}.pid_baseline.manifest", root, errors
            )

    if level == "strong":
        reproduced = entry.get("reproduced_by")
        if isinstance(reproduced, dict):
            reproducers = [reproduced]
        elif isinstance(reproduced, list) and reproduced:
            reproducers = reproduced
        else:
            errors.append(f"{prefix}: 'strong' results require 'reproduced_by' metadata")
            reproducers = []
        for idx, item in enumerate(reproducers):
            if not isinstance(item, dict):
                errors.append(f"{prefix}.reproduced_by[{idx}]: must be a mapping")
                continue
            for key in ("reference", "hardware", "date"):
                val = item.get(key)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"{prefix}.reproduced_by[{idx}]: missing non-empty '{key}'")

    return errors


def validate_results_index(data: Any, *, root: Path = ROOT) -> list[str]:
    """Validate the structure and every entry of ``docs/results/index.yaml``."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["results index root must be a YAML mapping"]

    if data.get("schema_version") != 1:
        errors.append("schema_version must be 1")

    for doc_key in ("policy", "protocol"):
        rel = data.get(doc_key)
        if not isinstance(rel, str) or not rel.strip():
            errors.append(f"'{doc_key}' must be a non-empty repo-relative path")
        elif not (root / rel).is_file():
            errors.append(f"'{doc_key}' file not found: {rel}")

    readme_status = data.get("readme_status")
    if readme_status not in VALID_README_STATUSES:
        errors.append(f"'readme_status' must be one of {sorted(VALID_README_STATUSES)}")

    results = data.get("results")
    if not isinstance(results, list):
        errors.append("'results' must be a list")
        return errors

    seen_ids: set[str] = set()
    reportable_count = 0
    for idx, entry in enumerate(results):
        errors.extend(_validate_entry(entry, idx, seen_ids, root))
        if isinstance(entry, dict) and entry.get("evidence_level") in README_ELIGIBLE_LEVELS:
            reportable_count += 1

    if readme_status == "published_results_indexed" and reportable_count == 0:
        errors.append(
            "readme_status is 'published_results_indexed' but no reportable or strong entry exists"
        )

    return errors


def validate_readme_claims(readme_text: str, index_data: dict[str, Any]) -> list[str]:
    """Check that README performance claims and figures align with the results index."""
    errors: list[str] = []
    if "docs/RESULTS.md" not in readme_text:
        errors.append("README.md must link docs/RESULTS.md")
    if "docs/results/index.yaml" not in readme_text:
        errors.append("README.md must link docs/results/index.yaml")

    raw_results = index_data.get("results", [])
    entries_by_id: dict[str, dict[str, Any]] = {
        entry["id"]: entry
        for entry in raw_results
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
    }
    reportable_ids = {
        entry_id
        for entry_id, entry in entries_by_id.items()
        if entry.get("evidence_level") in README_ELIGIBLE_LEVELS
    }
    reportable_figures: set[str] = set()
    for entry_id in reportable_ids:
        for fig in entries_by_id[entry_id].get("figures", []):
            if isinstance(fig, str):
                reportable_figures.add(fig.lstrip("./"))
            elif isinstance(fig, dict):
                target = fig.get("path") or fig.get("url")
                if isinstance(target, str):
                    reportable_figures.add(target.lstrip("./"))

    markers = RESULT_MARKER_RE.findall(readme_text)
    for marker_id in markers:
        if marker_id not in entries_by_id:
            errors.append(f"README references unknown result id '{marker_id}'")
        elif marker_id not in reportable_ids:
            level = entries_by_id[marker_id].get("evidence_level")
            errors.append(
                f"README references result '{marker_id}' with evidence_level='{level}'; "
                "only reportable or strong entries may back README claims"
            )

    for match in IMAGE_REF_RE.finditer(readme_text):
        src = (match.group(1) or match.group(2) or "").strip()
        normalized = src.lstrip("./")
        filename = Path(normalized).name
        is_result_image = (
            filename in BENCHMARK_PLOT_FILENAMES
            or normalized.startswith(("docs/results/", "experiments/results/"))
        )
        if is_result_image and normalized not in reportable_figures:
            errors.append(
                f"README embeds result figure '{src}' not backed by a reportable/strong "
                "entry in docs/results/index.yaml"
            )

    if not reportable_ids or index_data.get("readme_status") == "no_unity_results_claimed":
        lowered = readme_text.lower()
        if (
            "no unity training result is claimed" not in lowered
            and "no unity results claimed" not in lowered
        ):
            errors.append(
                "README must state that no Unity training results are claimed while "
                "docs/results/index.yaml has no reportable or strong entries"
            )
        if markers:
            errors.append("README must not include result markers while no results are published")
        if METRIC_CLAIM_ROW_RE.search(readme_text):
            errors.append(
                "README contains a numeric performance claim table while "
                "docs/results/index.yaml has no reportable or strong entries"
            )

    return errors


def _make_valid_entry(tmp_path: Path, *, level: str = "reportable") -> dict[str, Any]:
    results_dir = tmp_path / "docs" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(REQUIRED_RUN_MANIFEST_ARTIFACTS):
        (results_dir / name).write_text("{}\n", encoding="utf-8")
    figure = results_dir / "reward_vs_steps.png"
    figure.write_bytes(b"png")

    entry: dict[str, Any] = {
        "id": f"unity-{level}-ppo",
        "title": "PPO vs PID on held-out Unity seeds",
        "claim_summary": "PPO evaluated on 3 seeds against live Unity.",
        "evidence_level": level,
        "use_mock": False,
        "code_revision": "a" * 40,
        "config_hash": "b" * 64,
        "seeds": {
            "train": [1000, 2000, 3000],
            "eval_held_out": [100000, 100001, 100002],
            "train_episodes_per_seed": 100,
        },
        "environment_version": {
            "unity": "6000.3.29f1",
            "observation_version": 2,
            "chopstick_rl": "0.1.0",
        },
        "hardware": {
            "cpu": "AMD Ryzen 9 7950X",
            "gpu": "NVIDIA RTX 4090",
            "os": "Linux-6.8-x86_64",
            "wall_clock_seconds": 3600.0,
        },
        "run_manifests": [
            "docs/results/run_metadata.json",
            "docs/results/summary.json",
            "docs/results/config.yaml",
            "docs/results/comparison_summary.json",
        ],
        "checkpoint_hashes": {
            "ppo_seed1000/latest.pt": "c" * 64,
        },
        "command": [
            (
                "uv run --project python python -m chopstick_rl.evaluation.compare "
                "--runs run1 run2 run3 --include-pid --pid-seed 100000 --pid-episodes 3"
            )
        ],
        "figures": ["docs/results/reward_vs_steps.png"],
        "pid_baseline": {
            "seed": 100000,
            "episodes": 3,
            "use_mock": False,
            "manifest": "docs/results/run_metadata.json",
        },
    }
    if level == "strong":
        entry["reproduced_by"] = {
            "reference": "https://github.com/darshi1337/chopstick-rl/issues/999",
            "hardware": "Intel i7-13700K + RTX 4070",
            "date": "2026-12-20",
        }
    return entry


def test_policy_protocol_and_pr_template_exist_and_align() -> None:
    """Core policy, protocol, index, and PR template files exist with required terms."""
    for required in (
        RESULTS_POLICY_PATH,
        BENCHMARK_PROTOCOL_PATH,
        RESULTS_INDEX_PATH,
        README_PATH,
        PR_TEMPLATE_PATH,
    ):
        assert required.is_file(), f"missing required file: {required}"

    policy_text = RESULTS_POLICY_PATH.read_text(encoding="utf-8")
    for level in EVIDENCE_LEVELS:
        assert f"`{level}`" in policy_text, f"missing evidence level '{level}' in docs/RESULTS.md"
    for field in (
        "code_revision",
        "config_hash",
        "seeds",
        "environment_version",
        "hardware",
        "run_manifests",
        "checkpoint_hashes",
        "command",
    ):
        assert f"`{field}`" in policy_text, f"missing field '{field}' in docs/RESULTS.md"

    protocol_text = BENCHMARK_PROTOCOL_PATH.read_text(encoding="utf-8")
    for term in (
        "real_env_steps",
        "model_sim_steps",
        "search_sim_steps",
        "PIDBaseline",
        "--eval-deterministic",
        "confidence interval",
    ):
        assert term in protocol_text, f"missing '{term}' in docs/BENCHMARK_PROTOCOL.md"

    pr_template = PR_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "docs/results/index.yaml" in pr_template
    assert "docs/RESULTS.md" in pr_template


def test_live_results_index_and_readme_claims_are_valid() -> None:
    """The committed results index and README stay in sync and schema-valid."""
    index_data = yaml.safe_load(RESULTS_INDEX_PATH.read_text(encoding="utf-8"))
    readme_text = README_PATH.read_text(encoding="utf-8")

    assert validate_results_index(index_data, root=ROOT) == []
    assert validate_readme_claims(readme_text, index_data) == []


def test_validate_results_index_accepts_reportable_and_strong_entries(tmp_path: Path) -> None:
    """Valid reportable and strong entries pass schema and artifact validation."""
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "RESULTS.md").write_text("# Policy\n", encoding="utf-8")
    (tmp_path / "docs" / "BENCHMARK_PROTOCOL.md").write_text("# Protocol\n", encoding="utf-8")

    index_data = {
        "schema_version": 1,
        "policy": "docs/RESULTS.md",
        "protocol": "docs/BENCHMARK_PROTOCOL.md",
        "readme_status": "published_results_indexed",
        "results": [
            _make_valid_entry(tmp_path, level="reportable"),
            _make_valid_entry(tmp_path, level="strong"),
        ],
    }
    assert validate_results_index(index_data, root=tmp_path) == []


def test_validate_results_index_rejects_invalid_entries(tmp_path: Path) -> None:
    """Missing metadata, mock claims, seed overlap, or missing reproduction fail loudly."""
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "RESULTS.md").write_text("# Policy\n", encoding="utf-8")
    (tmp_path / "docs" / "BENCHMARK_PROTOCOL.md").write_text("# Protocol\n", encoding="utf-8")

    bad_entry = _make_valid_entry(tmp_path, level="strong")
    bad_entry["use_mock"] = True
    bad_entry["config_hash"] = "not-a-sha256"
    bad_entry["seeds"]["train"] = [100, 200]
    bad_entry["seeds"]["eval_held_out"] = [105, 106, 107]
    bad_entry.pop("checkpoint_hashes")
    bad_entry.pop("reproduced_by")

    errors = validate_results_index(
        {
            "schema_version": 1,
            "policy": "docs/RESULTS.md",
            "protocol": "docs/BENCHMARK_PROTOCOL.md",
            "readme_status": "published_results_indexed",
            "results": [bad_entry],
        },
        root=tmp_path,
    )
    joined = "\n".join(errors)
    assert "use_mock: false" in joined
    assert "config_hash" in joined
    assert "at least 3 training seeds" in joined
    assert "overlap training episode seeds" in joined
    assert "missing required field 'checkpoint_hashes'" in joined
    assert "reproduced_by" in joined


def test_validate_results_index_rejects_duplicate_eval_seeds_and_incomplete_manifests(
    tmp_path: Path,
) -> None:
    """Duplicate held-out eval seeds and incomplete run_manifests are rejected."""
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "RESULTS.md").write_text("# Policy\n", encoding="utf-8")
    (tmp_path / "docs" / "BENCHMARK_PROTOCOL.md").write_text("# Protocol\n", encoding="utf-8")

    dup_eval_entry = _make_valid_entry(tmp_path, level="reportable")
    dup_eval_entry["seeds"]["eval_held_out"] = [100000, 100000]
    dup_eval_entry["pid_baseline"]["seed"] = 100000
    dup_eval_entry["pid_baseline"]["episodes"] = 1
    dup_eval_entry["run_manifests"] = ["docs/results/run_metadata.json"]

    errors = validate_results_index(
        {
            "schema_version": 1,
            "policy": "docs/RESULTS.md",
            "protocol": "docs/BENCHMARK_PROTOCOL.md",
            "readme_status": "published_results_indexed",
            "results": [dup_eval_entry],
        },
        root=tmp_path,
    )
    joined = "\n".join(errors)
    assert "'seeds.eval_held_out' must not contain duplicates" in joined
    assert "comparison_summary.json, config.yaml, summary.json" in joined

    bundle_entry = _make_valid_entry(tmp_path, level="reportable")
    bundle_entry["run_manifests"] = [
        {
            "url": "https://example.org/releases/v0.1/ppo_benchmark_bundle.tar.gz",
            "sha256": "d" * 64,
            "contains": [
                "run_metadata.json",
                "summary.json",
                "config.yaml",
                "comparison_summary.json",
            ],
        }
    ]
    assert (
        validate_results_index(
            {
                "schema_version": 1,
                "policy": "docs/RESULTS.md",
                "protocol": "docs/BENCHMARK_PROTOCOL.md",
                "readme_status": "published_results_indexed",
                "results": [bundle_entry],
            },
            root=tmp_path,
        )
        == []
    )

    unpinned_bundle = _make_valid_entry(tmp_path, level="reportable")
    unpinned_bundle["run_manifests"] = [
        {
            "url": "https://example.org/releases/v0.1/ppo_benchmark_bundle.tar.gz",
            "contains": [
                "run_metadata.json",
                "summary.json",
                "config.yaml",
                "comparison_summary.json",
            ],
        }
    ]
    bundle_errors = validate_results_index(
        {
            "schema_version": 1,
            "policy": "docs/RESULTS.md",
            "protocol": "docs/BENCHMARK_PROTOCOL.md",
            "readme_status": "published_results_indexed",
            "results": [unpinned_bundle],
        },
        root=tmp_path,
    )
    assert any("requires a 'sha256' digest" in err for err in bundle_errors)


def test_validate_readme_claims_rejects_unbacked_and_low_evidence_claims(tmp_path: Path) -> None:
    """README cannot cite smoke/preliminary entries or unindexed figures/tables."""
    empty_index = {
        "schema_version": 1,
        "policy": "docs/RESULTS.md",
        "protocol": "docs/BENCHMARK_PROTOCOL.md",
        "readme_status": "no_unity_results_claimed",
        "results": [],
    }
    bad_readme = (
        "See [policy](docs/RESULTS.md) and [index](docs/results/index.yaml).\n"
        "![Reward](docs/results/reward_vs_steps.png)\n"
        "| Metric | Value |\n|---|---|\n| Catch success rate | 85% |\n"
    )
    errors = validate_readme_claims(bad_readme, empty_index)
    joined = "\n".join(errors)
    assert "not backed by a reportable/strong entry" in joined
    assert "no Unity training results are claimed" in joined
    assert "numeric performance claim table" in joined

    prelim_entry = _make_valid_entry(tmp_path, level="preliminary")
    prelim_index = {
        "schema_version": 1,
        "policy": "docs/RESULTS.md",
        "protocol": "docs/BENCHMARK_PROTOCOL.md",
        "readme_status": "no_unity_results_claimed",
        "results": [prelim_entry],
    }
    prelim_readme = (
        "No Unity training result is claimed.\n"
        "[policy](docs/RESULTS.md) [index](docs/results/index.yaml)\n"
        f"<!-- result: {prelim_entry['id']} -->\n"
    )
    prelim_errors = validate_readme_claims(prelim_readme, prelim_index)
    assert any("evidence_level='preliminary'" in err for err in prelim_errors)

    reportable_entry = _make_valid_entry(tmp_path, level="reportable")
    reportable_index = {
        "schema_version": 1,
        "policy": "docs/RESULTS.md",
        "protocol": "docs/BENCHMARK_PROTOCOL.md",
        "readme_status": "published_results_indexed",
        "results": [reportable_entry],
    }
    valid_readme = (
        "[policy](docs/RESULTS.md) [index](docs/results/index.yaml)\n"
        f"<!-- result: {reportable_entry['id']} -->\n"
        "![Reward](docs/results/reward_vs_steps.png)\n"
    )
    assert validate_readme_claims(valid_readme, reportable_index) == []
