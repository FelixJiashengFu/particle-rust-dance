@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Start on wgpu. Only an explicit external selection starts Python or WSL.
if not defined PARTICLE_DANCE_PYTHON if exist "%~dp0.engine-env\Scripts\python.exe" set "PARTICLE_DANCE_PYTHON=%~dp0.engine-env\Scripts\python.exe"
set "PARTICLE_DANCE_OPENMM_PLATFORM=CUDA"
if not defined PARTICLE_DANCE_OPENMM_PRECISION set "PARTICLE_DANCE_OPENMM_PRECISION=mixed"
if not defined PARTICLE_DANCE_LAMMPS_WSL set "PARTICLE_DANCE_LAMMPS_WSL=home"
if not defined PARTICLE_DANCE_KOKKOS_MODE set "PARTICLE_DANCE_KOKKOS_MODE=mixed"
"%~dp0particle-dance.exe" gui --lang zh %*
