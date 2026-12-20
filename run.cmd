@echo off
setlocal
pushd "%~dp0" || exit /b 1

if /i "%~1"=="Setup" call :create_env
if errorlevel 1 goto :finish
if /i "%~1"=="Help" goto :help
if "%~1"=="" goto :help

if not exist ".venv-matchday\Scripts\python.exe" (
    echo Run .\run.cmd Setup to create the project environment. 1>&2
    popd
    exit /b 1
)
".venv-matchday\Scripts\python.exe" -X utf8 run.py %*
goto :finish

:help
echo .\run.cmd Setup ^| Test ^| Train ^| Predict ^| Dashboard ^| Refresh ^| Live
goto :finish

:finish
set "matchday_exit=%errorlevel%"
popd
exit /b %matchday_exit%

:create_env
if exist ".venv-matchday\Scripts\python.exe" exit /b 0
where py.exe >nul 2>nul
if not errorlevel 1 (
    py -3.12 -m venv .venv-matchday
    if not errorlevel 1 exit /b 0
)
where python.exe >nul 2>nul
if not errorlevel 1 (
    python.exe -c "import sys; raise SystemExit(not ((3, 11) <= sys.version_info[:2] <= (3, 13)))"
    if not errorlevel 1 (
        python.exe -m venv .venv-matchday
        if not errorlevel 1 exit /b 0
    )
)
set "matchday_runtime=data\processed\python312"
if not exist "%matchday_runtime%\tools\python.exe" (
    if not exist "%matchday_runtime%" mkdir "%matchday_runtime%"
    curl.exe --fail --location --silent --show-error --retry 2 "https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg" -o "%matchday_runtime%\python.zip"
    if errorlevel 1 exit /b 1
    tar.exe -xf "%matchday_runtime%\python.zip" -C "%matchday_runtime%"
    if errorlevel 1 exit /b 1
)
"%matchday_runtime%\tools\python.exe" -m venv .venv-matchday
exit /b %errorlevel%
