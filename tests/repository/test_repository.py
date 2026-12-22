import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REMOVED = (
    "apps", "packages", "services", "infra/railway", "infra/vercel",
    "railway.json", "vercel.json", "package.json", "pnpm-*.yaml",
    "docs/api", "docs/frontend-conventions.md", "docs/design-system.md",
    "docs/app-workflows.md", "docs/features", "docs/images",
    "docs/exec-plans/sample.json", "examples/bridgedata-v2-shards.tsv",
)
AUDIT = {".github/workflows/audit.yml", "scripts/audit_deps.py"}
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
    assert scripts == {"scripts/audit_deps.py", "scripts/tests/test-gpu-prefix.sh"}
    assert (REPO / "docs/exec-plans/completed/initial-scaffold.md").is_file()


def test_source_configuration_and_workflows_have_no_removed_tooling():
    suffixes = {".py", ".sh", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".js", ".mjs", ".ts"}
    filenames = {".gitignore", "Makefile", "Dockerfile", ".env.example", "uv.lock"}
    ignored = {"__pycache__", "build", "dist", "docs", "env", "node_modules", "reports", "venv"}
    exempt = AUDIT | {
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
    for command in (
        "bash scripts/tests/test-gpu-prefix.sh",
        "bash -n infra/gpu-vm/setup.sh",
        "bash -n examples/fetch.sh",
    ):
        assert re.search(rf"(?m)^\t{re.escape(command)}$", makefile)


def test_placeholder_configuration_lists_only_supported_settings():
    template = read(".env.example")
    variables = re.findall(r"(?m)^(?:# )?([A-Z][A-Z0-9_]+)=", template)
    assert sorted(variables) == [
        "B2_APPLICATION_KEY", "B2_APPLICATION_KEY_ID", "B2_BUCKET_NAME",
        "B2_PUBLIC_URL_BASE", "B2_REGION", "B2_SAMPLE_ROOT",
    ]
