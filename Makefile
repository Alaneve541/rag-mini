PY ?= python

.PHONY: install eval ask serve clean

install:
	$(PY) -m pip install -r requirements.txt

eval:
	$(PY) -m ragmini.cli eval
	@echo "--- report ---"
	@cat reports/eval-report.md

ask:
	$(PY) -m ragmini.cli ask "$(Q)"

serve:
	$(PY) -m ragmini.cli serve --port 8000

clean:
	rm -rf __pycache__ ragmini/__pycache__ eval.log
