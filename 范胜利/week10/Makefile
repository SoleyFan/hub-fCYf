PYTHON ?= python3

.PHONY: install run web test check clean

install:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) -m webrag

web:
	$(PYTHON) -m webrag.web --port 8770

test:
	$(PYTHON) -m unittest discover -s tests -v

check:
	$(PYTHON) -m compileall -q webrag main.py tests

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
