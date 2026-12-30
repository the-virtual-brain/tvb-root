"""Regression tests for the Unix source installer."""

import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != "posix", reason="Requires a POSIX shell")
@pytest.mark.parametrize("in_venv", [True, False])
def test_install_destination(tmp_path, in_venv):
    """Run the installer with a real interpreter and a stand-in pip module."""
    if in_venv:
        venv.EnvBuilder(with_pip=False).create(tmp_path)
        bin_dir = tmp_path / "bin"
    else:
        bin_dir = tmp_path
        (bin_dir / "python3").symlink_to(sys._base_executable)

    (tmp_path / "pip.py").write_text(
        "import os, sys\n"
        "print(os.path.basename(os.getcwd()), *sys.argv[1:])\n"
    )
    result = subprocess.run(
        [shutil.which("sh"), "install_full_tvb.sh"], cwd=Path(__file__).parent,
        env={"PATH": str(bin_dir), "PYTHONPATH": str(tmp_path)},
        capture_output=True, text=True, check=True,
    )
    suffix = "" if in_venv else " --user"
    assert result.stdout.splitlines() == [
        "tvb_framework install -e . --no-deps" + suffix,
        "tvb_storage install -e . --no-deps" + suffix,
        "tvb_library install . --no-deps" + suffix,
        "tvb_contrib install -e . --no-deps" + suffix,
        "tvb_bin install -e ." + suffix,
        "tvb_build install -e . --no-deps" + suffix,
    ]
