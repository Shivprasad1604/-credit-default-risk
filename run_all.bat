@echo off
REM Runs the whole pipeline on Windows: double-click or run "run_all.bat"
python -m pip install -r requirements.txt || goto :error
python src\sql_layer.py || goto :error
python src\eda.py || goto :error
python src\train.py || goto :error
python src\risk_analysis.py || goto :error
python src\export_powerbi.py || goto :error
echo Done. Charts and portfolio_scored.csv are in reports\
pause
exit /b 0
:error
echo A step failed. Read the message above.
pause
exit /b 1
