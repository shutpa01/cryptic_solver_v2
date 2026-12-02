@echo off
REM Nightly crossword scrape + solve — 00:30 UK time, catch-up at 02:30 (Task Scheduler)
REM Logs to logs\nightly_YYYY-MM-DD.log

cd /d C:\Users\shute\PycharmProjects\cryptic_solver_V2

set PYTHON=C:\Users\shute\PycharmProjects\cryptic_solver_V2\.venv\Scripts\python.exe
set LOG_DATE=%date:~6,4%-%date:~3,2%-%date:~0,2%

REM Long-lived Claude token (made with `claude setup-token`, valid 1 year) so the
REM nightly's claude calls survive an expired interactive login. Set for THIS run
REM only — interactive sessions and /rc keep the normal login. File lives outside
REM the repo; if it's missing the nightly uses the normal login as before.
set TOKEN_FILE=%USERPROFILE%\.claude\nightly_oauth_token.txt
if exist "%TOKEN_FILE%" (
    set /p CLAUDE_CODE_OAUTH_TOKEN=<"%TOKEN_FILE%"
    echo [%date% %time%] nightly_run.bat: using long-lived token from %TOKEN_FILE% >> logs\nightly_%LOG_DATE%.log
) else (
    echo [%date% %time%] nightly_run.bat: no token file, using normal login >> logs\nightly_%LOG_DATE%.log
)

%PYTHON% scripts\nightly_run.py >> logs\nightly_%LOG_DATE%.log 2>&1
