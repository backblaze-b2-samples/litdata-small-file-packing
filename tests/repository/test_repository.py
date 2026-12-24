import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REMOVED = (
    "apps", "packages", "services", "infra/railway", "infra/vercel",
    "railway.json", "vercel.json", "package.json", "pnpm-*.yaml",
    "docs/api", "docs/frontend-conventions.md", "docs/design-system.md",
    "docs/app-workflows.md", "docs/features", "docs/images",
    "examples/bridgedata-v2-shards.tsv",
)
WEB_TERMS = re.compile(
    r"\b(?:node\.js|nodejs|node_modules|setup-node|pnpm|npm|fastapi|next\.js|nextjs|railway|vercel)\b"
    r"|(?m:^[ \t]*(?:- run: |run: )?node[ \t]+)|\b(?:FROM|image:)\s+node(?=[:@\s])",
    re.IGNORECASE,
)


def read(relative: str) -> str:
    return (REPO / relative).read_text(encoding="utf-8")


def test_removed_paths_and_scripts_are_absent():
    remaining = [str(path.relative_to(REPO)) for pattern in REMOVED for path in REPO.glob(pattern)]
    assert remaining == []
    scripts = {
        path.relative_to(REPO).as_posix()
        for path in (REPO / "scripts").rglob("*")
        if path.is_file() and path.suffix in {".py", ".sh", ".js", ".mjs", ".cjs", ".ts", ".json"}
    }
    assert scripts == {"scripts/audit_deps.py"}
    assert {path.name for path in (REPO / "infra/gpu-vm").iterdir() if path.is_file()} == {"README.md", "setup.sh"}


def test_third_party_notices_include_scaffold_attribution_and_licenses():
    notices = read("THIRD_PARTY_NOTICES.md")
    assert (
        "https://github.com/backblaze-b2-samples/vibe-coding-starter-kit/commit/"
        "24e8214c0370606118a54dac0173c5a751af2ff3" in notices
    )
    licenses = dict(re.findall(r"(?m)^\| ([^|]+?) \| ([\w.-]+) \|", notices))
    assert licenses.items() >= {
        "LitData": "Apache-2.0",
        "boto3": "Apache-2.0",
        "PyTorch": "BSD-3-Clause",
        "BridgeData V2": "CC-BY-4.0",
    }.items()


def test_source_configuration_and_workflows_have_no_removed_tooling():
    suffixes = {".py", ".sh", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".js", ".mjs", ".ts"}
    filenames = {".gitignore", "Makefile", "Dockerfile", ".env.example", "uv.lock"}
    ignored = {"__pycache__", "build", "dist", "docs", "env", "node_modules", "reports", "venv"}
    exempt = {
        "scripts/audit_deps.py",
        "tests/repository/test_repository.py", "tests/core/test_dependency_lock.py", "tests/repository/test_docs.py",
    }
    matches = []
    for folder, dirs, files in os.walk(REPO):
        dirs[:] = [name for name in dirs if name == ".github" or (not name.startswith(".") and name not in ignored)]
        for name in files:
            path = Path(folder, name)
            relative = path.relative_to(REPO).as_posix()
            if relative in exempt or (name.startswith(".env") and name != ".env.example"):
                continue
            if name not in filenames and path.suffix not in suffixes and not relative.startswith(".github/"):
                continue
            if not path.is_symlink() and (match := WEB_TERMS.search(read(relative))):
                matches.append((relative, match.group()))
    assert sorted(matches) == []


def test_ci_runs_one_required_read_only_job_for_all_pull_requests():
    workflow = read(".github/workflows/ci.yml")
    assert re.search(r"(?m)^on:\n  pull_request:\n  push:\n    branches: \[main\]\n\npermissions:", workflow)
    assert re.search(r"(?m)^permissions:\n  contents: read\n\njobs:", workflow)
    jobs = workflow.split("\njobs:\n", 1)[1]
    assert re.findall(r"(?m)^  (\w[\w-]*):$", jobs) == ["verify"]
    assert re.search(r"(?m)^    name: Verify \(make verify\)$", jobs)
    assert re.search(r"(?m)^    timeout-minutes: [1-9]\d*$", jobs)
    assert not re.search(r"(?m)^\s+(?:- )?(?:if|permissions):", jobs)
    assert not re.search(r"\bsecrets\s*[.\[]|\b(?:token|secrets):|\b(?:GH|GITHUB)_TOKEN\b", workflow)
    assert re.search(r"(?m)^          persist-credentials: false$", jobs)
    assert re.findall(r"(?m)^      - run: (.+)$", jobs) == ["make setup", "make verify"]


def test_workflow_actions_are_pinned():
    ci_actions = []
    for path in sorted((REPO / ".github/workflows").iterdir()):
        if path.suffix in {".yml", ".yaml"}:
            actions = re.findall(r"(?m)^\s*(?:- )?uses:\s*(\S+)", path.read_text(encoding="utf-8"))
            assert all(re.fullmatch(r"[^@]+@[0-9a-f]{40}", action) for action in actions), path.name
            if path.name == "ci.yml":
                ci_actions = [action.split("@")[0] for action in actions]
    assert ci_actions == ["actions/checkout", "actions/setup-python", "astral-sh/setup-uv"]


def test_dependabot_updates_root_dependencies_and_actions_weekly():
    config = read(".github/dependabot.yml")
    assert re.search(r"(?m)^version: 2$", config)
    updates = re.findall(
        r"(?m)^  - package-ecosystem: (\S+)\n    directory: /\n    schedule:\n      interval: weekly$",
        config,
    )
    assert sorted(updates) == ["github-actions", "uv"]
    assert config.count("package-ecosystem:") == len(updates)


def test_make_verify_runs_offline_checks_after_setup():
    makefile = read("Makefile")
    assert "\tuv sync --locked --all-extras\n" in makefile
    assert "verify: lint test\n" in makefile
    assert "\tuv lock --check --offline\n" in makefile
    assert "\tuv run --offline --locked --no-sync ruff check\n" in makefile
    assert "\tuv run --offline --locked --no-sync pytest" in makefile
    assert re.findall(r"(?m)^\t(bash .+)$", makefile) == [
        "bash -n infra/gpu-vm/setup.sh", "bash -n examples/bridgedata/fetch.sh",
    ]


def test_gpu_setup_needs_no_storage_root_and_checks_cuda(tmp_path):
    tools = tmp_path / "bin"
    python = tmp_path / ".venv/bin/python"
    tools.mkdir()
    python.parent.mkdir(parents=True)
    commands = {
        tools / "cloud-init": 'test "$*" = "status --wait"',
        tools / "curl": "exit 99",
        tools / "uv": r"""
if [[ "$*" == --version ]]; then
  printf 'uv 0.11.26\n'
else
  test "$*" = "sync --locked --all-extras" &&
    test -d "$TMPDIR" && test -d "$UV_CACHE_DIR" && touch locked-sync
fi
""",
        tools / "df": r"""
if [[ "$*" == --output=target* ]]; then
  printf 'Mounted on\n%s\n' "$PWD"
else
  printf 'Avail Mounted on\n1000 %s\n' "$PWD"
fi
""",
        python: """
[[ "$1" == -c && "$2" == *torch.cuda.is_available* ]] &&
  test -f locked-sync && touch cuda-checked
""",
    }
    for path, body in commands.items():
        path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
        path.chmod(0o700)
    (tmp_path / "uv.lock").touch()
    env = {"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(tmp_path)}
    command = ["bash", str(REPO / "infra/gpu-vm/setup.sh")]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "cuda-checked").is_file()

    rejected = subprocess.run([*command, "verify"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10)
    assert rejected.returncode == 2
    assert rejected.stderr == "Usage: bash infra/gpu-vm/setup.sh [setup]\n"


def test_placeholder_configuration_lists_only_supported_settings():
    template = read(".env.example")
    variables = re.findall(r"(?m)^(?:# )?([A-Z][A-Z0-9_]+)=", template)
    assert sorted(variables) == [
        "B2_APPLICATION_KEY", "B2_APPLICATION_KEY_ID", "B2_BUCKET_NAME",
        "B2_PUBLIC_URL_BASE", "B2_REGION", "B2_SAMPLE_ROOT",
    ]
