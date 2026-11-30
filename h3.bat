@echo off
setlocal
set "ROOT=%~dp0"
python "%ROOT%src\cli.py" %*
endlocal
