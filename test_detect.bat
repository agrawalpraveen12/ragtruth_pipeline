@echo off
cd /d "C:\Users\praveen agarwal\Desktop\hallu_rag"
venv\Scripts\python.exe -c "import sys; sys.stdout.reconfigure(encoding='utf-8', line_buffering=True); sys.stderr.reconfigure(encoding='utf-8', line_buffering=True); import detection.run_detection; print('import ok')" > test_out.log 2> test_err.log
echo exit:%ERRORLEVEL% >> test_out.log
