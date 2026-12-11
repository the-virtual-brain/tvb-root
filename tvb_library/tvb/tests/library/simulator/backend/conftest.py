# -*- coding: utf-8 -*-
#
# Collection guards for the backend test directory.
#
# The compiled cpp extension is built for CPython >= 3.11 (version-specific
# cp311 on 3.11 and cp312-abi3 stable ABI on >= 3.12; see
# tvb/simulator/backend/cpp/README.md, "Support matrix & wheel policy").
# On Python < 3.11 CMake skips the extension, so the whole cpp test surface
# is out of scope: ignore it at collection instead of failing every module
# with a ModuleNotFoundError.  (Pure-Python reference paths collect everywhere.)

import sys

if sys.version_info < (3, 11):
    collect_ignore_glob = ["test_cpp_*.py"]
