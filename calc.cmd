@echo off
py -3 "%~dp0calc.py" %*
exit /b %errorlevel%
