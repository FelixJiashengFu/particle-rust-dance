@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PD_ENV=%~dp0.engine-env"
echo Optional local OpenMM and LAMMPS setup for Particle/Dance.
echo Uses Python 3.12 and downloads binary packages into "%PD_ENV%".
echo The six built-in choices do not need this installation.
set "PD_MM=openmm"
set "PD_PAUSE=yes"
if /i "%~1"=="--cuda" set "PD_MM=openmm[cuda12]"
if /i "%~2"=="--cuda" set "PD_MM=openmm[cuda12]"
if /i "%~1"=="--no-pause" set "PD_PAUSE=no"
if /i "%~2"=="--no-pause" set "PD_PAUSE=no"
if exist "%PD_ENV%\pyvenv.cfg" if exist "%PD_ENV%\Scripts\python.exe" goto :packages
if exist "%PD_ENV%" (
    echo This environment already exists. No files have been changed.
    goto :failed
)
set "PD_PY=python"
python -I -c "import sys; sys.exit(sys.version_info[:2] != (3,12))" >nul 2>nul
if errorlevel 1 set "PD_PY=py -3.12"
%PD_PY% -I -c "import sys; sys.exit(sys.version_info[:2] != (3,12) or sys.maxsize < 2**32)" >nul 2>nul
if errorlevel 1 (
    echo Install 64-bit Python 3.12 or choose your own Python in Studio.
    goto :failed
)
%PD_PY% -I -m venv "%PD_ENV%"
if errorlevel 1 goto :failed

:packages
"%PD_ENV%\Scripts\python.exe" -I -c "import sys; sys.exit(sys.version_info[:2] != (3,12) or sys.maxsize < 2**32 or sys.prefix == sys.base_prefix)"
if errorlevel 1 goto :failed
"%PD_ENV%\Scripts\python.exe" -I -m pip install --only-binary=:all: numpy==2.5.5 "%PD_MM%==8.6.1" lammps==2025.7.22.4.0
if errorlevel 1 goto :failed
"%PD_ENV%\Scripts\python.exe" -I -c "import openmm, numpy; print('OpenMM',openmm.__version__)"
if errorlevel 1 goto :failed
if not exist "%SystemRoot%\System32\msmpi.dll" (
    if /i "%PD_MM%"=="openmm[cuda12]" (
        echo OpenMM with CUDA installed. WSL GPU LAMMPS does not need Microsoft MPI.
        echo Open Studio-CUDA.cmd. See docs\CUDA.md for WSL setup.
        if /i "%PD_PAUSE%"=="yes" pause
        exit /b 0
    )
    echo OpenMM is ready. LAMMPS also needs Microsoft MPI.
    echo Download msmpisetup.exe from https://www.microsoft.com/en-us/download/details.aspx?id=105289
    echo Run the Microsoft installer, then run this script again to verify LAMMPS.
    if /i "%PD_PAUSE%"=="yes" pause
    exit /b 2
)
"%PD_ENV%\Scripts\python.exe" -I -c "from lammps import lammps; m=lammps(cmdargs=['-log','none','-screen','none']); print('LAMMPS',m.version()); ok=m.has_style('pair','lj/smooth/linear'); m.close(); raise SystemExit(0 if ok else 1)"
if errorlevel 1 goto :failed
if /i "%PD_MM%"=="openmm[cuda12]" (
    echo Open Studio-CUDA.cmd to start on wgpu. For GPU LAMMPS see docs\CUDA.md.
) else (
    echo Ready. Open Try-Engines.cmd to start on Particle/Dance and choose an engine.
)
if /i "%PD_PAUSE%"=="yes" pause
exit /b 0

:failed
echo Setup did not complete. See docs\ENGINE-SWITCHING.md for manual setup.
if /i "%PD_PAUSE%"=="yes" pause
exit /b 1
