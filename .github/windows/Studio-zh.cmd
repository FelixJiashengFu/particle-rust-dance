@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not defined PARTICLE_DANCE_PYTHON if exist "%~dp0.engine-env\Scripts\python.exe" set "PARTICLE_DANCE_PYTHON=%~dp0.engine-env\Scripts\python.exe"
"%~dp0particle-dance.exe" gui --lang zh %*
