import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from b2_dataset_chunks.cli import build_parser
from b2_dataset_chunks.storage_errors import access_denied

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
COMMANDS = DOCS / "commands.md"
README = ROOT / "README.md"
PAGES = (
    README,
    ROOT / "AGENTS.md",
    ROOT / "CLAUDE.md",
    ROOT / "GEMINI.md",
    ROOT / "ARCHITECTURE.md",
    ROOT / "THIRD_PARTY_NOTICES.md",
    ROOT / "ASSETS.md",
    ROOT / "infra/gpu-vm/README.md",
    DOCS / "exec-plans/completed/initial-scaffold.md",
    DOCS / "exec-plans/tech-debt-tracker.md",
    *sorted(DOCS.glob("*.md")),
)
LINK = re.compile(r"\[[^\]\n]+\]\(<?([^)>\s]+)>?\)")
FENCE = re.compile(r"^\x60{3}[^\n]*\n.*?^\x60{3}[ \t]*$", re.M | re.S)
OPTION = re.compile(r"(?<![\w-])(?:--[a-z][\w-]*|-h)\b")
INVOCATION = re.compile(
    r"\bb2-dataset-chunks\s+(?P<core>[\w-]+)"
    r"|\bexamples\.bridgedata\.(?P<bridge>[a-z_]+)\b"
    r"|\b(?P<fetch>bash examples/fetch\.sh)\b"
    r"|\b(?P<generic>python\s+examples/generic/train\.py)\b"
)
STEPS = ("fetch", "prepare", "upload", "pack", "inspect", "benchmark", "train", "list", "delete")
BRIDGE_COMMANDS = ("fetch", "prepare", "train", "bridge_probe")


def _read(path):
    return path.read_text(encoding="utf-8")


def _anchors(path):
    headings = re.findall(r"^#{1,6}\s+(.+)$", FENCE.sub("", _read(path)), re.M)
    anchors = set()
    for heading in headings:
        slug = re.sub(r"[^\w -]", "", heading.lower().strip()).replace(" ", "-")
        anchor = slug
        suffix = 1
        while anchor in anchors:
            anchor = f"{slug}-{suffix}"
            suffix += 1
        anchors.add(anchor)
    return anchors


def test_relative_links_and_anchors_resolve():
    broken = []
    for page in PAGES:
        for link in LINK.findall(FENCE.sub("", _read(page))):
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (page.parent / unquote(url.path)).resolve() if url.path else page
            if not target.exists():
                broken.append(f"{page.relative_to(ROOT)}: missing {link}")
            elif url.fragment:
                anchor = unquote(url.fragment)
                if target.suffix == ".md" and anchor in _anchors(target):
                    continue
                if (
                    target.suffix == ".py"
                    and re.fullmatch(r"L[1-9]\d*", anchor)
                    and int(anchor[1:]) <= len(_read(target).splitlines())
                ):
                    continue
                broken.append(f"{page.relative_to(ROOT)}: missing anchor {link}")
    assert not broken, "\n".join(broken)


def _core_options():
    parser = build_parser()
    commands = next(action.choices for action in parser._actions if isinstance(action.choices, dict))
    options = {"core": set(OPTION.findall(parser.format_help()))}
    options.update({name: set(OPTION.findall(command.format_help())) for name, command in commands.items()})
    return options


def _script_options():
    scripts = {f"bridgedata.{name}": ["-m", f"examples.bridgedata.{name}"] for name in BRIDGE_COMMANDS}
    if (ROOT / "examples/generic/train.py").is_file():
        scripts["generic.train"] = ["examples/generic/train.py"]
    result = {}
    for name, args in scripts.items():
        help_text = subprocess.run(
            [sys.executable, *args, "--help"], cwd=ROOT, text=True, capture_output=True, check=True, timeout=30
        ).stdout
        result[name] = set(OPTION.findall(help_text))
    return result


def _command(match):
    if match["bridge"]:
        return f"bridgedata.{match['bridge']}"
    if match["fetch"]:
        return "bridgedata.fetch"
    if match["generic"]:
        return "generic.train"
    return "core" if match["core"].startswith("-") else match["core"]


def _check_options(line, options, problems):
    matches = list(INVOCATION.finditer(line))
    for index, match in enumerate(matches):
        name = _command(match)
        if name == "generic.train" and name not in options:
            continue  # The relative-link check reports the missing example.
        if name not in options:
            problems.append(f"Unknown command {name!r}: {line.strip()}")
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
        extra = set(OPTION.findall(line[match.start():end])) - options[name]
        if extra:
            problems.append(f"Unknown options for {name}: {sorted(extra)}")


def test_documented_cli_options_exist():
    options = _core_options() | _script_options()
    documented_options = set().union(*options.values())
    problems = []
    for page in PAGES:
        content = re.sub(r"\\\n\s*", " ", _read(page))
        for block in FENCE.findall(content):
            for line in block.splitlines()[1:-1]:
                _check_options(line, options, problems)
        for line in FENCE.sub("", content).splitlines():
            if line.startswith("|"):
                _check_options(line, options, problems)
            else:
                for code in re.findall(r"\x60([^\x60]+)\x60", line):
                    _check_options(code, options, problems)
                    if code.startswith("--"):
                        extra = set(OPTION.findall(code)) - documented_options
                        if extra:
                            problems.append(f"Unknown options in {page.relative_to(ROOT)}: {sorted(extra)}")
    assert not problems, "\n".join(problems)


def test_command_reference_links_to_source():
    rows = [
        line for line in _read(COMMANDS).splitlines()
        if line.startswith("|") and (INVOCATION.search(line) or "bash infra/gpu-vm/setup.sh" in line)
    ]
    found = {_command(match) for row in rows for match in INVOCATION.finditer(row)}
    required = {*_core_options(), *(f"bridgedata.{name}" for name in BRIDGE_COMMANDS), "generic.train"}
    assert required <= found, sorted(required - found)
    for row in rows:
        sources = [
            link for link in LINK.findall(row)
            if not urlsplit(link).scheme and urlsplit(link).path.endswith((".py", ".sh"))
        ]
        assert sources, row


def test_walkthrough_steps_have_command_source_mark_and_checks():
    steps = re.split(r"^## \d+\. ", _read(DOCS / "walkthrough.md"), flags=re.M)[1:]
    assert len(steps) == len(STEPS)
    problems = []
    for step, name in zip(steps, STEPS, strict=True):
        commands = [_command(match).split(".")[-1] for block in FENCE.findall(step) for match in INVOCATION.finditer(block)]
        mark = "Example only" if name in {"fetch", "prepare", "train"} else "Reusable"
        if commands != [name]:
            problems.append(f"{name}: expected one command, got {commands}")
        if f"**{mark}**" not in step:
            problems.append(f"{name}: missing {mark} mark")
        if not any(urlsplit(link).path.endswith(".py") for link in LINK.findall(step)):
            problems.append(f"{name}: missing source link")
        expected = step.partition("**Expected:**")[2]
        if not re.search(r"^- \S", expected, re.M):
            problems.append(f"{name}: missing Expected bullets")
    assert not problems, "\n".join(problems)


def test_readme_word_and_faq_limits():
    readme = re.sub(r"<!--.*?-->", "", _read(README), flags=re.S)
    assert len(re.findall(r"\S*[A-Za-z0-9]\S*", readme)) <= 1200
    faq = re.split(r"^## FAQ\s*$", FENCE.sub("", readme), flags=re.M)[1]
    faq = re.split(r"^## ", faq, maxsplit=1, flags=re.M)[0]
    questions = re.findall(r"^(?:#{3,6}\s+.+\?|\*\*[^*\n]+\?\*\*)\s*$", faq, re.M)
    assert 3 <= len(questions) <= 5


@pytest.mark.parametrize(
    "pattern",
    [
        r"\b(?:FastAPI|Next\.js|pnpm|Railway|Vercel|browser UI|synthetic)\b",
        r"\b(?:49 estimated|19 chunks)\b",
        r"\b(?:accuracy|MAE|RMSE|loss|model quality)\b.{0,35}(?:[=:]\s*\d|\d+%|\d+\.\d+)",
        chr(0x2014),
    ],
    ids=["obsolete vocabulary", "obsolete storage figures", "model quality figures", "em dash"],
)
def test_published_content(pattern):
    matches = [
        f"{page.relative_to(ROOT)}:{number}: {line.strip()}"
        for page in PAGES
        for number, line in enumerate(_read(page).splitlines(), 1)
        if re.search(pattern, line, re.I)
    ]
    assert not matches, "\n".join(matches)


def test_setup_anchor_matches_storage_error():
    message = str(access_denied("sample/"))
    link = re.search(r"docs/setup-b2\.md#([\w-]+)", message)
    assert link
    assert link[1] in _anchors(DOCS / "setup-b2.md")


def test_b2_cli_authorize_recipe_prompts_without_displaying_the_response():
    setup = _read(DOCS / "setup-b2.md")
    (recipe,) = [block for block in FENCE.findall(setup) if "b2 account authorize" in block]
    script = 'b2() { test "$*" = "account authorize" && printf "fixture response\\n"; }\n'
    script += "\n".join(recipe.splitlines()[1:-1])
    result = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True)
    assert result.stdout == ""
    assert "key ID" in result.stderr
