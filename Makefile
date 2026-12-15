PYTHON ?= .venv/bin/python
RUFF := uvx ruff@0.17.7
PRETTIER := npx --yes prettier@3.10.3

.PHONY: check format
check:
	$(RUFF) check .
	$(RUFF) format --check .
	npx --yes eslint@9.39.1 console/static
	$(PRETTIER) --check console/static eslint.config.mjs tests/*.mjs
	$(PYTHON) -m unittest discover -s tests
	$(PYTHON) -m unittest discover -s xds/tests/hs_capture
	node --test tests/*.mjs

format:
	$(RUFF) format .
	$(PRETTIER) --write console/static eslint.config.mjs tests/*.mjs
