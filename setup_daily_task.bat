@echo off
REM Registers a Windows scheduled task that runs the logger Sun-Thu at 16:00, 18:00 and 21:00 (after EGX closes).
REM Three runs = three chances per day; each one simply replaces that day's rows, so extra runs are harmless.
REM "StartWhenAvailable" = if the laptop was off at run time, it runs as soon as it is back on.
REM "WakeToRun" = wakes the laptop from sleep (not from shut down) to run.
REM Runs only while you are logged in, because it opens a real Chrome window (off-screen).
REM Double-click this file once. To remove the task later:  schtasks /Delete /TN "EGX Derivatives Logger" /F

set "BAT=%~dp0run_logger.bat"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$a = New-ScheduledTaskAction -Execute '%BAT%' -WorkingDirectory '%~dp0';" ^
  "$d = 'Sunday','Monday','Tuesday','Wednesday','Thursday';" ^
  "$t = @('16:00','18:00','21:00') | ForEach-Object { New-ScheduledTaskTrigger -Weekly -DaysOfWeek $d -At $_ };" ^
  "$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew;" ^
  "Register-ScheduledTask -TaskName 'EGX Derivatives Logger' -Action $a -Trigger $t -Settings $s -Force | Out-Null;" ^
  "Write-Host 'Scheduled: EGX Derivatives Logger, Sun-Thu 16:00 / 18:00 / 21:00'"
pause
