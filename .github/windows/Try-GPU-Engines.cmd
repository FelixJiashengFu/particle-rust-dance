@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem A new, isolated example. Never reload an existing Studio session.
"%~dp0Studio-CUDA.cmd" --fresh --config "%~dp0tools\examples\engine-switch.yml" --ui-demo engines %*
