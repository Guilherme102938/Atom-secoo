@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "VENV_DIR=.venv"
set "PY_EXE=%VENV_DIR%\Scripts\python.exe"
set "REQ=requirements.txt"
set "SCRIPT=webcam_keras_infer.py"
set "LOG_DIR=logs"
set "LOG_FILE=%LOG_DIR%\last_run.log"

title PROJETO ATHON - execucao

echo ============================================================
echo  PROJETO ATHON - preparo e execucao
echo  Pasta: %CD%
echo ============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Python nao encontrado no PATH.
    echo Instale Python 3.10 ou superior de https://www.python.org/downloads/
    echo e marque a opcao "Add python.exe to PATH".
    goto :fim_erro
)

if not exist "%REQ%" (
    echo [ERRO] Arquivo %REQ% nao encontrado nesta pasta.
    goto :fim_erro
)

if not exist "%SCRIPT%" (
    echo [ERRO] Arquivo %SCRIPT% nao encontrado nesta pasta.
    goto :fim_erro
)

if not exist "%PY_EXE%" (
    echo Criando ambiente virtual em %VENV_DIR%...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERRO] Nao foi possivel criar o ambiente virtual.
        goto :fim_erro
    )
    echo.
)

if not exist "%PY_EXE%" (
    echo [ERRO] Python do venv nao encontrado: %PY_EXE%
    goto :fim_erro
)

echo Atualizando pip...
"%PY_EXE%" -m pip install --upgrade pip --quiet
if errorlevel 1 (
    echo [AVISO] Falha ao atualizar pip; continuando mesmo assim.
)

echo Instalando dependencias de %REQ%...
"%PY_EXE%" -m pip install -r "%REQ%"
if errorlevel 1 (
    echo [ERRO] Falha ao instalar dependencias.
    goto :fim_erro
)

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

rem Menos ruido das mensagens oneDNN no log (opcional)
set TF_ENABLE_ONEDNN_OPTS=0

echo.
echo ------------------------------------------------------------
echo  Iniciando %SCRIPT%  (logs tambem em %LOG_FILE%)
echo  Encerre a webcam com Q ou ESC na janela do OpenCV.
echo ------------------------------------------------------------
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$log = Join-Path (Get-Location) '%LOG_FILE%'; " ^
    "$py  = Join-Path (Get-Location) '%PY_EXE%'; " ^
    "$scr = Join-Path (Get-Location) '%SCRIPT%'; " ^
    "Write-Host ('[{0}] Inicio da execucao' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')); " ^
    "& $py $scr 2>&1 | ForEach-Object { if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.ToString() } else { $_ } } | Tee-Object -FilePath $log"

set "EXITCODE=%ERRORLEVEL%"
echo.
echo ------------------------------------------------------------
if %EXITCODE% equ 0 (
    echo  Encerrado com sucesso (codigo 0^).
) else (
    echo  Encerrado com codigo de erro: %EXITCODE%
)
echo  Log completo: %CD%\%LOG_FILE%
echo ------------------------------------------------------------
pause
exit /b %EXITCODE%

:fim_erro
echo.
pause
exit /b 1
