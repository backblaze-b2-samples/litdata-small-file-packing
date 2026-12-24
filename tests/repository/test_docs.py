import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from streaming_transport import install_transport, run_spawn_reader, store_objects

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
    r"|\b(?P<fetch>bash examples/bridgedata/fetch\.sh)\b"
    r"|\b(?P<generic>python\s+examples/generic/train\.py)\b"
)
STEPS = ("fetch", "prepare", "upload", "pack", "inspect", "benchmark", "compare", "train", "list", "delete")
BRIDGE_COMMANDS = ("fetch", "prepare", "compare", "train")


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
    return {
        name: {flag for action in command._actions for flag in action.option_strings}
        for name, command in {"core": parser, **commands}.items()
    }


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


def test_command_reference_covers_commands_and_links_to_source():
    options = _core_options() | _script_options()
    found = []
    sections = re.split(r"^#{2,3} ", _read(COMMANDS), flags=re.M)
    for section in sections:
        usage = re.search(r"^Usage (.+)$", section, re.M)
        if not usage:
            continue
        sources = [
            link for link in LINK.findall(section)
            if not urlsplit(link).scheme and urlsplit(link).path.endswith((".py", ".sh"))
        ]
        invocation = INVOCATION.search(usage[1])
        storage_effect = r"^Writes .+ to B2\b"
        if invocation and _command(invocation) == "delete":
            storage_effect = r"^Deletes .+ from B2\b"
        assert sources and FENCE.search(section) and re.search(storage_effect, section, re.M), usage[0]
        if invocation:
            name = _command(invocation)
            found.append(name)
            option_lines = re.findall(r"^- (.+?) \(", section, re.M)
            documented = {option for line in option_lines for option in OPTION.findall(line)}
            assert documented == options[name], name
        else:
            assert "bash infra/gpu-vm/setup.sh" in usage[1]
            found.append("gpu")
    assert len(found) == len(set(found))
    assert set(found) == {*options, "gpu"}
    bridge_commands = [*(f"bridgedata.{name}" for name in BRIDGE_COMMANDS), "gpu"]
    assert found[-len(bridge_commands):] == bridge_commands


def test_walkthrough_steps_have_command_source_mark_and_checks():
    steps = re.split(r"^## \d+\. ", _read(DOCS / "walkthrough.md"), flags=re.M)[1:]
    assert len(steps) == len(STEPS)
    problems = []
    for step, name in zip(steps, STEPS, strict=True):
        commands = [_command(match).split(".")[-1] for block in FENCE.findall(step) for match in INVOCATION.finditer(block)]
        mark = "Example only" if name in {"fetch", "prepare", "compare", "train"} else "Reusable"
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


def test_walkthrough_diagram_commands_match_steps():
    walkthrough = _read(DOCS / "walkthrough.md")
    commands = [
        line.strip() for block in FENCE.findall(walkthrough)
        for line in block.splitlines()[1:-1] if INVOCATION.search(line)
    ]
    setup = walkthrough.split("## 1.")[0]
    assert (
        "git clone https://github.com/backblaze-b2-samples/litdata-small-file-packing\n"
        "cd litdata-small-file-packing"
    ) in setup
    assert 'export B2_SAMPLE_ROOT="litdata-small-file-packing/"' in setup
    assert "make setup\nsource .venv/bin/activate" in setup
    assert walkthrough.count("source .venv/bin/activate") == 1
    assert all(command.startswith(("python -m ", "b2-dataset-chunks ")) for command in commands)
    assert all("--prefix" not in command.split() for command in commands)
    diagram = ET.parse(DOCS / "walkthrough.svg")
    labels = ("".join(element.itertext()).strip() for element in diagram.iter("{http://www.w3.org/2000/svg}text"))
    numbered_commands = [
        (int(number), command) for number, command in pairwise(labels)
        if number.isdecimal() and INVOCATION.search(command)
    ]
    assert len(commands) == len(STEPS)
    assert sorted(numbered_commands) == list(enumerate(commands, start=1))


def test_walkthrough_intro_states_download_size_file_count_and_short_run():
    from examples.bridgedata.catalog import DEFAULT_SHARD_COUNT, select_shards

    shards = select_shards(DEFAULT_SHARD_COUNT)
    download_gb = sum(shard.size_bytes for shard in shards) / 1_000_000_000
    intro = _read(DOCS / "walkthrough.md").split("## Before you start")[0]
    assert f"{download_gb:.1f} GB" in intro
    assert "68,650 files" in intro
    assert "`--shards 3`" in intro


def test_readme_word_and_faq_limits():
    readme = re.sub(r"<!--.*?-->", "", _read(README), flags=re.S)
    assert len(re.findall(r"\S*[A-Za-z0-9]\S*", readme)) <= 1200
    faq = re.split(r"^## FAQ\s*$", FENCE.sub("", readme), flags=re.M)[1]
    faq = re.split(r"^## ", faq, maxsplit=1, flags=re.M)[0]
    questions = re.findall(r"^(?:#{3,6}\s+.+\?|\*\*[^*\n]+\?\*\*)\s*$", faq, re.M)
    assert 3 <= len(questions) <= 5


def test_numbered_source_links_point_to_the_named_functions():
    problems = []
    for page in (COMMANDS, DOCS / "walkthrough.md"):
        links = re.findall(r"\[`(\w+)`\]\(([^)]+\.py)#L(\d+)\)", _read(page))
        for name, target, line in links:
            source = _read(page.parent / target).splitlines()
            if not re.match(rf"\s*def {name}\(", source[int(line) - 1]):
                problems.append(f"{page.name} links {name} to {target} line {line}")
    assert not problems, "\n".join(problems)


@pytest.fixture
def adaptation_objects(s3, capfd):
    from b2_dataset_chunks.cli import main

    example = ROOT / "examples/generic"
    folder = str(example / "files")
    assert main(["pack", "own-files", "--folder", folder, "--workers", "1"]) == 0
    assert main(["pack", "support-pairs", "--folder", folder, "--workers", "1", "--group-by", "stem",
                 "--item-fn", f"{example / 'item.py'}:build_item"]) == 0
    capfd.readouterr()
    return {key: versions[0].body for key, versions in s3.objects.items()}


@pytest.mark.parametrize(("heading", "output"), [
    ("Dataset options", "First shuffled message has "),
    ("Batch byte fields", "Collated 4 byte tensors"),
    ("Hold out validation items", "19 fit items, 5 validation items"),
])
def test_adaptation_python_examples(heading, output, adaptation_objects, tmp_path, monkeypatch, capfd):
    guide = _read(DOCS / "adapt.md")
    match = re.search(rf"^### {heading}\n.*?^\x60{{3}}python\n(.*?)^\x60{{3}}$", guide, re.M | re.S)
    assert match, f"Missing runnable example for {heading}"
    data = tmp_path / "objects"
    store_objects(data, adaptation_objects)
    install_transport(monkeypatch, data, tmp_path / "requests")
    scope = {}
    exec(compile(match[1], f"docs/adapt.md ({heading})", "exec"), scope)
    assert output in capfd.readouterr().out
    if heading == "Hold out validation items":
        fit = {item["index"] for item in scope["fit"]}
        validation = {item["index"] for item in scope["validation"]}
        assert fit.isdisjoint(validation) and fit | validation == set(range(24))
    elif heading == "Batch byte fields":
        assert [bytes(tensor.tolist()) for tensor in scope["batch"]["data"]] == [
            (ROOT / "examples/generic/files" / path).read_bytes() for path in scope["batch"]["path"]
        ]


def test_separate_project_recipe_prints_its_optimizer_result(adaptation_objects, tmp_path):
    guide = _read(DOCS / "adapt.md")
    script = re.search(r"cat > train\.py <<'PY'\n(.*?)^PY$", guide, re.M | re.S)
    assert script
    run, _ = run_spawn_reader(tmp_path, adaptation_objects, script[1])
    assert run.returncode == 0, run.stderr
    assert re.search(r"^Trained on 4 messages\. Loss \d+\.\d+$", run.stdout, re.M)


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
