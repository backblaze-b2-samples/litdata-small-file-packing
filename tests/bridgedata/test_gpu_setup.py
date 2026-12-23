import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SETUP = Path(__file__).resolve().parents[2] / "infra/gpu-vm/setup.sh"
INSTALLER = b"touch installer-ran\n"


@pytest.mark.parametrize(("valid", "cloud_exit"), [(True, 0), (False, 0), (True, 2), (True, 1), (True, 3)])
def test_gpu_setup_checks_cloud_init_and_installer(tmp_path, valid, cloud_exit):
    tools = tmp_path / "bin"
    tools.mkdir()
    (tmp_path / ".venv/bin").mkdir(parents=True)
    body = INSTALLER if valid else INSTALLER + b"# changed\n"
    (tmp_path / "installer").write_bytes(body)
    script = tmp_path / "setup.sh"
    digest = hashlib.sha256(INSTALLER).hexdigest()
    script.write_text(re.sub(r"(?m)^UV_INSTALLER_SHA256=.*$", f"UV_INSTALLER_SHA256={digest}", SETUP.read_text()))
    commands = {
        tools / "cloud-init": f"exit {cloud_exit}",
        tools / "curl": """
while (( $# )); do
  if [[ "$1" == -o ]]; then
    cp installer "$2"
    exit
  fi
  shift
done
cat installer
""",
        tools / "uv": """
test -f installer-ran || exit 1
if [[ "$1" == --version ]]; then
  printf 'uv 0.11.26\n'
else
  test "$*" = "sync --locked --all-extras"
fi
""",
        tools / "df": """
if [[ "$*" == --output=target* ]]; then
  printf 'Mounted on\n%s\n' "$PWD"
else
  printf 'Avail Mounted on\n1000 %s\n' "$PWD"
fi
""",
        tmp_path / ".venv/bin/python": "exit 0",
    }
    if shutil.which("sha256sum", path="/usr/bin:/bin") is None:
        commands[tools / "sha256sum"] = "exec shasum -a 256"
    for path, command in commands.items():
        path.write_text(f"#!/bin/bash\n{command}\n")
        path.chmod(0o700)
    result = subprocess.run(
        ["bash", str(script)], cwd=tmp_path,
        env={"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(tmp_path), "TMPDIR": str(tmp_path)},
        capture_output=True, text=True, timeout=10,
    )
    installer_ran = (tmp_path / "installer-ran").exists()
    if cloud_exit not in (0, 2):
        assert not installer_ran
        assert result.returncode == cloud_exit
        assert f"cloud-init status --wait failed (exit {cloud_exit})." in result.stderr
    elif valid:
        assert installer_ran, result.stderr
        assert result.returncode == 0, result.stderr
    else:
        assert not installer_ran
        assert result.returncode != 0
        assert "SHA-256" in result.stderr
