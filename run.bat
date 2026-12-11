@echo off
cd /d %~dp0
echo Installing libraries (first time only)...
python -m pip install -q -r requirements.txt
echo Starting the web interface...
python server.py
pause
