@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\face-id-demo\venv"
if /i "%~1"=="--preparar" (
    uv sync --locked --no-dev
    if errorlevel 1 goto :error
    shift
)
if not exist "%UV_PROJECT_ENVIRONMENT%\Scripts\python.exe" (
    echo Ejecuta demo\iniciar.cmd --preparar una vez.
    goto :error
)
set "OPCIONES="
:argumentos
if "%~1"=="" goto :arrancar
set OPCIONES=%OPCIONES% %1
shift
goto :argumentos
:arrancar
"%UV_PROJECT_ENVIRONMENT%\Scripts\python.exe" -m demo.app %OPCIONES%
set "RESULTADO=%ERRORLEVEL%"
popd
exit /b %RESULTADO%
:error
popd
exit /b 1
