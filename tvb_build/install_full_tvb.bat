@echo off

rem Use this script to install TVB from the main code sources repo, to the current python installation

cd ..

cd tvb_framework
pip install -e . --no-deps
cd ..

cd tvb_storage
pip install -e . --no-deps
cd ..

if not "%TVB_SKIP_LIBRARY_INSTALL%"=="1" (
    cd tvb_library
    rem non-editable: the compiled nanobind extension ships in the install
    pip install . --no-deps
    if errorlevel 1 exit /b %errorlevel%
    cd ..
)

cd tvb_contrib
pip install -e . --no-deps
cd ..

cd tvb_bin
pip install -e .
cd ..

cd tvb_build
pip install -e . --no-deps
