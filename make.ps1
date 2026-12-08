# Windows equivalent of the Makefile.   .\make.ps1 day1 | day2 | force | test | validate | ui | api | demo
param([string]$target = "day1")
$env:PYTHONPATH = "src"
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
switch ($target) {
    "day1"     { & $py -m logpulse.run day1; if ($?) { & $py -m logpulse.validate_contracts }; if ($?) { & $py -m pytest -q tests } }
    "force"    { & $py -m logpulse.run day1 --force; if ($?) { & $py -m logpulse.validate_contracts }; if ($?) { & $py -m pytest -q tests } }
    "day2"     { & $py -m logpulse.day2.run; if ($?) { & $py -m logpulse.validate_contracts --day2 }; if ($?) { & $py -m pytest -q tests } }
    "test"     { & $py -m pytest -q tests }
    "validate" { & $py -m logpulse.validate_contracts --day2 }
    "ui"       { & $py -m streamlit run ui/Home.py }
    "api"      { & $py -m uvicorn logpulse.api:app --port 8000 }
    "demo"     { Start-Process $py -ArgumentList "-m uvicorn logpulse.api:app --port 8000" -NoNewWindow; & $py -m streamlit run ui/Home.py }
    default    { Write-Host "targets: day1 day2 force test validate ui api demo" }
}
exit $LASTEXITCODE
