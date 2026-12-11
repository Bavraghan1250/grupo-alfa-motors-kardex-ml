@echo off
title Grupo Alfa Motors S.A.C. - Sistema ML Auditoria Kardex
color 1F
echo ============================================================================
echo   GRUPO ALFA MOTORS S.A.C. - SISTEMA ML DE AUDITORIA FISICA DE KARDEX
echo ============================================================================
echo.
echo [1/3] Verificando entorno Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] No se encontro Python instalado en el sistema.
    echo Por favor instala Python 3.10 o superior desde https://www.python.org/
    pause
    exit /b 1
)

if exist ".venv\Scripts\activate.bat" (
    echo [2/3] Activando entorno virtual .venv...
    call ".venv\Scripts\activate.bat"
) else (
    echo [2/3] Verificando librerias requeridas...
    python -c "import gradio, sklearn, openpyxl, matplotlib" >nul 2>&1
    if errorlevel 1 (
        echo Instalando dependencias por primera vez, por favor espere...
        pip install -r requirements.txt
    )
)

echo [3/3] Iniciando interfaz web en http://127.0.0.1:7860 ...
echo       No cierre esta ventana mientras utilice el sistema.
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:7860"
python app.py
pause
