# Linux / macOS / Docker. On Windows use:  .\make.ps1 day1 | day2 | demo
PY ?= python
export PYTHONPATH := src

.PHONY: day1 day2 test validate ui api demo up clean-processed
day1:            ## every Day 1 step in order (skips finished ones), then the contract gate and the tests
	$(PY) -m logpulse.run day1 && $(PY) -m logpulse.validate_contracts && $(PY) -m pytest -q tests
day2:            ## correlate -> predict -> recommend -> evaluations -> report, then the Day 1 + Day 2 contract gate and tests
	$(PY) -m logpulse.day2.run && $(PY) -m logpulse.validate_contracts --day2 && $(PY) -m pytest -q tests
test:
	$(PY) -m pytest -q tests
validate:
	$(PY) -m logpulse.validate_contracts --day2
ui:
	$(PY) -m streamlit run ui/Home.py
api:
	$(PY) -m uvicorn logpulse.api:app --host 0.0.0.0 --port 8000
demo:            ## API + UI side by side (Ctrl+C stops both)
	$(PY) -m uvicorn logpulse.api:app --port 8000 & $(PY) -m streamlit run ui/Home.py
up:              ## Docker: pipeline once, then api + ui
	docker compose up --build
