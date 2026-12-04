#!/usr/bin/env bash
set -e

cd ..

python -m pip install --upgrade build numpy

rm -Rf dist
mkdir dist

declare -a folders2pack=("tvb_framework" "tvb_library" "tvb_contrib" "tvb_storage")

if [[ "${1:-}" != "" ]]; then
    echo "Received param: " "$1"
    folders2pack=("$1")
fi

for pipPackage in "${folders2pack[@]}"; do
    echo "============================="
    echo " Packing: " $pipPackage
    echo "============================="

    cd "$pipPackage"
    if [[ "$pipPackage" == "tvb_library" ]]; then
        # Pre-generate all 5 dfungen files hermetically and build/verify the
        # sdist only. Repaired platform wheels (manylinux/macOS/Windows) are
        # built and published via .github/workflows/wheels.yml — never upload
        # an unrepaired linux_x86_64.whl to PyPI.
        rm -rf generated
        PYTHONPATH="$PWD" python tvb/simulator/backend/cpp/dfungen.py \
            --strict \
            --only-supported \
            --hermetic \
            --entry-name tvb_builtin_dfun \
            --out-dir generated

        python -m build --sdist

        python - <<'PY'
import glob
import json
import tarfile

sdists = glob.glob("dist/tvb_library-*.tar.gz")
assert len(sdists) == 1, sdists
expected = {
    "generated/models_gen.cpp",
    "generated/models_kernels_gen.hpp",
    "generated/models_meta_gen.cpp",
    "generated/models_gen.json",
    "generated/models_manifest.json",
}
found = {}
meta_bytes = None
with tarfile.open(sdists[0], "r:gz") as tf:
    for m in tf.getmembers():
        for rel in expected:
            if m.name.endswith("/" + rel):
                found[rel] = m.size
                if rel == "generated/models_gen.json":
                    meta_bytes = tf.extractfile(m).read()
missing = sorted(expected - set(found))
assert not missing, f"tvb_library sdist missing generated files: {missing}"
for rel, sz in sorted(found.items()):
    assert sz > 0, f"tvb_library sdist generated file is empty: {rel}"
meta = json.loads(meta_bytes.decode("utf-8"))
assert len(meta) == 27 and "MontbrioPazoRoxin" in meta, len(meta)
print("Verified tvb_library sdist bundles all 5 generated files:", sorted(found))
PY

        rm -rf generated
    else
        python -m build --sdist --wheel
    fi

    mv dist/* ../dist/
    rm -rf dist build
    cd ..
done

echo "============================="
echo " Packing: tvb-rest-client"
echo "============================="
cd tvb_framework
mv pyproject.toml pyproject_bck.toml
mv pyproject_rest_client.toml pyproject.toml
python -m build --sdist --wheel
mv pyproject.toml pyproject_rest_client.toml
mv pyproject_bck.toml pyproject.toml
mv dist/* ../dist/
rm -R dist
rm -R build
cd ..

echo "============================="
echo " Packing: tvb-bids-monitor"
echo "============================="
cd tvb_framework
mv pyproject.toml pyproject_bck.toml
mv pyproject_bids_monitor.toml pyproject.toml
python -m build --sdist --wheel
mv pyproject.toml pyproject_bids_monitor.toml
mv pyproject_bck.toml pyproject.toml
mv dist/* ../dist/
rm -R dist
rm -R build
cd ..

## After manual check, do the actual deploy on Pypi
# twine upload dist/*
