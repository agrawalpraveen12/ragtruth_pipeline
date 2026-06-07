@echo off
cd /d "C:\Users\praveen agarwal\Desktop\hallu_rag"
venv\Scripts\python.exe -u detection\run_detection.py > detection_output.log 2> detection_error.log
echo Exit code: %ERRORLEVEL% >> detection_output.log
