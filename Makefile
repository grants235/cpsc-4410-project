PY := .venv/bin/python
export HOME := $(CURDIR)/artifacts/home
export ZKFAITH_SRS ?= local-test
export MPLCONFIGDIR := $(CURDIR)/artifacts/matplotlib
export MPLBACKEND := Agg
export PIP_CACHE_DIR := $(CURDIR)/.venv/pip-cache
.PHONY: install test test-zk experiments plaintext proofs figures report reproduce
install:
	python3.11 -m venv .venv
	$(PY) -m pip install -e .
test:
	$(PY) -m pytest -q -m 'not zk'
test-zk:
	$(PY) -m pytest -s -m zk
plaintext:
	$(PY) -m scripts.run_e1_sensitivity
	$(PY) -m scripts.analysis
	$(PY) -m scripts.run_e2_adversarial
	$(PY) -m scripts.run_e3_disclosure
	$(PY) -m scripts.recovery
proofs:
	$(PY) -m scripts.run_e4_tamper
	$(PY) -m scripts.audit_agreement
	$(PY) -m scripts.run_e5_cost
experiments: plaintext proofs
figures:
	$(PY) -m scripts.make_figures
report:
	pandoc report/description.md $$(test ! -f results/summary.md || echo results/summary.md) --pdf-engine=xelatex -V geometry:margin=1in -o report/description.pdf
reproduce: install test probe test-zk check-circuits experiments figures report paper acceptance verify-saved
.PHONY: probe
probe:
	$(PY) -m scripts.probe_ezkl
	$(PY) -m pytest -s tests/test_zk.py::test_toy
.PHONY: offline-check
offline-check:
	$(PY) -m scripts.offline_check
.PHONY: e4 e5
e4:
	$(PY) -m scripts.run_e4_tamper
	$(PY) -m scripts.audit_agreement
e5:
	$(PY) -m scripts.run_e5_cost
.PHONY: check-circuits
check-circuits:
	$(PY) -m scripts.check_circuits
.PHONY: acceptance
acceptance:
	$(PY) -m scripts.acceptance
.PHONY: status
status:
	$(PY) -m scripts.status

.PHONY: paper
paper:
	$(PY) -m scripts.paper_assets
	cd report && pdflatex -interaction=nonstopmode -halt-on-error paper.tex > ../.venv/latex.log
	cd report && pdflatex -interaction=nonstopmode -halt-on-error paper.tex >> ../.venv/latex.log
	@test "$$(pdfinfo report/paper.pdf | awk '/^Pages:/ {print $$2}')" -eq 3

.PHONY: audit
audit:
	$(PY) -m scripts.audit_agreement

.PHONY: verify-saved
verify-saved:
	$(PY) -m scripts.verify_saved
