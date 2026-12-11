@echo off
setlocal
set "LEADS_ROOT=%~dp0"
set "OPENBLAS_NUM_THREADS=1"
set "MPLCONFIGDIR=%LEADS_ROOT%.acceptance\matplotlib"
set "NUMBA_CACHE_DIR=%LEADS_ROOT%.acceptance\numba"
set "PYVISTA_USERDATA_PATH=%LEADS_ROOT%.acceptance\pyvista"
set "QT_PLUGIN_PATH="
set "QT_QPA_PLATFORM_PLUGIN_PATH="
pushd "%LEADS_ROOT%RCAIDE_GUI" || exit /b 1
start "LEADS" "%LEADS_ROOT%runtime\pythonw.exe" -B -X utf8 "%LEADS_ROOT%RCAIDE_GUI\main.py"
set "LEADS_EXIT=%ERRORLEVEL%"
popd
exit /b %LEADS_EXIT%
