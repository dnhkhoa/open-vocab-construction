@echo off
rem Mo giao dien web. Bam dup file nay; neu rot mang no tu noi lai.
rem Chay lai chinh no bang "cmd /k" de cua so khong tu dong, ke ca khi loi.
if not "%~1"=="run" (
  start "Construction Site Safety - GIU CUA SO NAY MO" cmd /k ""%~f0" run"
  exit /b
)
setlocal
rem Neu thue may khac hoac doi cong: sua HOST va PORT theo lenh SSH cua Vast.
set HOST=YOUR_SERVER_IP
set PORT=22
set URL=http://127.0.0.1:17080
set LOG=%~dp0ket_noi.log
set OPENED=
set OPT=-o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=3
echo %date% %time% bat dau>>"%LOG%"

:loop
rem Da co ket noi khac dang chay thi dung chung, khong mo trung cong.
curl -fs -m 5 -o nul %URL%/health
if not errorlevel 1 (
  if not defined OPENED (
    set OPENED=1
    echo Web dang chay san: %URL%
    if not defined NOBROWSER start "" %URL%/
  )
  ping -n 4 127.0.0.1 >nul
  goto loop
)
echo %time% Dang ket noi toi server...
ssh -n %OPT% -p %PORT% root@%HOST% "bash /workspace/open_vocab_construction_safety/deploy/ensure_api.sh" 2>"%TEMP%\ovd_ssh_err.txt"
if errorlevel 1 (
  echo %date% %time% loi ket noi hoac API>>"%LOG%"
  type "%TEMP%\ovd_ssh_err.txt" >>"%LOG%"
  echo.
  echo CHUA KET NOI DUOC. Loi:
  type "%TEMP%\ovd_ssh_err.txt"
  echo Kiem tra Wi-Fi va may Vast con chay khong. Tu thu lai sau 3 giay...
  ping -n 4 127.0.0.1 >nul
  goto loop
)
if not defined OPENED (
  set OPENED=1
  if not defined NOBROWSER start "" /b cmd /c "ping -n 5 127.0.0.1 >nul & start %URL%/"
)
echo %date% %time% da noi>>"%LOG%"
echo %time% DA NOI. Web: %URL%  - giu cua so nay mo.
ssh -n -N %OPT% -o ExitOnForwardFailure=yes -L 17080:127.0.0.1:17080 -p %PORT% root@%HOST% 2>"%TEMP%\ovd_ssh_err.txt"
>>"%LOG%" echo %date% %time% rot ket noi, ma %errorlevel%
type "%TEMP%\ovd_ssh_err.txt" >>"%LOG%"
echo.
echo %time% MAT KET NOI. Dang tu noi lai, chua can lam gi...
type "%TEMP%\ovd_ssh_err.txt"
ping -n 2 127.0.0.1 >nul
goto loop
