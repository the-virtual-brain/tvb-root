#!/usr/bin/env bash

# Use this script to install TVB from the main code sources repo, to the current python installation

# Keep user installs outside virtual environments, even when system packages are writable.
set -- --user
if python3 -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)'; then
    set --
fi

cd ..

cd tvb_framework
python3 -m pip install -e . --no-deps "$@"
cd ..

cd tvb_storage
python3 -m pip install -e . --no-deps "$@"
cd ..

cd tvb_library
# non-editable: the compiled nanobind extension ships in the install; an
# editable install would re-run cmake on every tvb import (needs nanobind
# + cmake + ninja at runtime, and its rebuild hook crashes under a
# Jupyter kernel whose sys.stderr has no fileno)
python3 -m pip install . --no-deps "$@"
cd ..

cd tvb_contrib
python3 -m pip install -e . --no-deps "$@"
cd ..

cd tvb_bin
python3 -m pip install -e . "$@"
cd ..

cd tvb_build
python3 -m pip install -e . --no-deps "$@"
