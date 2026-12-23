import ast
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_core_has_no_example_dependencies_or_terms():
    terms = re.compile(r"bridgedata|robotics|rlds|\bcameras?\b|\bepisodes?\b", re.IGNORECASE)
    for path in (REPO / "src/b2_dataset_chunks").glob("*.py"):
        source = path.read_text()
        assert not terms.search(source), path
        for node in ast.walk(ast.parse(source)):
            imports = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
            assert not any(name.split(".")[0] == "examples" for name in imports), path
            assert all(not name.startswith("litdata.") or path.name == "litdata_io.py" for name in imports), path


def test_example_uses_public_core_names():
    public = {"open_dataset", "check_item", "compare_sources", "save_run", "read_run_file"}
    for path in (REPO / "examples/bridgedata").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert not any(alias.name.startswith("b2_dataset_chunks.") for alias in node.names), path
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("b2_dataset_chunks"):
                assert node.module == "b2_dataset_chunks" and all(alias.name in public for alias in node.names), path


def test_package_and_simple_commands_do_not_import_heavy_libraries(tmp_path):
    run = subprocess.run([sys.executable, "-c", """
import sys
import b2_dataset_chunks
from b2_dataset_chunks.cli import main
assert main(['--help']) == 0
assert main(['upload', 'sample', '.']) == 2
assert main(['list']) == 2
assert not {'litdata', 'torch'} & sys.modules.keys()
"""], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
