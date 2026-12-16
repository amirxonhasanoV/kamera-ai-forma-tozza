@echo off
chcp 65001 >nul
title Sinf kameralari boti (08:00-17:00)
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
"%~dp0venv\Scripts\python.exe" jadval.py %*
pause
