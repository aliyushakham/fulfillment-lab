.PHONY: install test lint demo experiment
install:
	python -m pip install -e '.[dev]'
test:
	python -m pytest -q
lint:
	python -m ruff check .
demo:
	python -m streamlit run app.py
experiment:
	fulfillment-lab experiment --seeds 10 --output artifacts/experiment
