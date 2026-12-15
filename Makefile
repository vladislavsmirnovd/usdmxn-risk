# make all  = download -> dataset -> Part A -> Part B -> report -> tests
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: all setup data direction vol var report test app clean

all: data direction vol var report test

setup:
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt; \
	else \
		python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt; \
	fi

data:
	$(PY) data/download.py
	$(PY) -m src.pipeline dataset

direction:
	$(PY) -m src.pipeline direction

vol:
	$(PY) -m src.pipeline vol

var:
	$(PY) -m src.pipeline var

report:
	$(PY) -m src.pipeline report

test:
	$(PY) -m pytest -q

app:
	$(PY) -m streamlit run app/dashboard.py

clean:
	rm -f data/processed/*.parquet data/processed/*.csv data/processed/*.pkl data/processed/*.txt
