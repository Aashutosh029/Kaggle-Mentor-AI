.PHONY: install run test clean

install:
	python -m venv venv
	venv/Scripts/pip install -r requirements.txt

run:
	venv/Scripts/streamlit run app/main.py

test:
	venv/Scripts/pytest tests/

clean:
	rm -rf __pycache__ .pytest_cache .coverage
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
