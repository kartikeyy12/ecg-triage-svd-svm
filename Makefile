SHELL := /bin/bash
.RECIPEPREFIX := >
VENV  := .venv
PY    := $(VENV)/bin/python
PIP   := $(VENV)/bin/pip
export PYTHONPATH := $(CURDIR)/src

.PHONY: setup data features train ablation noise own report test

setup:
> python3.11 -m venv $(VENV)
> $(PIP) install --upgrade pip
> $(PIP) install -r requirements.txt
> $(PIP) freeze > requirements.lock.txt

# Optional extra: make data NSRDB_N=3  (also fetches the first 3 nsrdb records)
data:
> $(PY) scripts/download_data.py --dbs mitdb nstdb $(if $(NSRDB_N),--nsrdb-n $(NSRDB_N),)
> $(PY) scripts/data_inventory.py

features:
> $(PY) scripts/build_features.py
train:
> $(PY) scripts/train.py
ablation:
> $(PY) scripts/ablation.py
noise:
> $(PY) scripts/noise_robustness.py
own:
> @echo "target 'own' is not implemented yet (milestone M6)"; exit 1
SESSION ?= data/sim/mitdb100_sim
REPORT_ARGS ?=
report:   # screening report: make report SESSION=data/sim/mitdb100_sim [REPORT_ARGS=--sample]
> PYTHONPATH=src python3 scripts/make_report.py $(SESSION) $(REPORT_ARGS)

test:
> $(PY) -m pytest -q

# --- M1 extras (not in the spec's target list) ---
PIO ?= $(HOME)/pio-venv/bin/pio
.PHONY: firmware sim
firmware:
> $(PIO) run -d firmware/ecg_logger
sim:
> $(PY) scripts/simulate_recording.py --record 100 --seconds 300
> $(PY) scripts/plot_raw.py data/sim/mitdb100_sim

# --- M2 extras ---
.PHONY: rpeaks
rpeaks:
> $(PY) scripts/validate_rpeaks.py

# --- M3 extras ---
.PHONY: quality
quality:
> $(PY) scripts/tune_quality_gate.py

# --- M4 second pass (DS1-only re-tune) ---
.PHONY: tune
tune:
> $(PY) scripts/tune_ds1.py

# --- M5a (gate re-tune against distortion labels) ---
.PHONY: quality5
quality5:
> $(PY) scripts/tune_gate_distortion.py

# --- M5a-2 (edge-offset rule on top of the SVD gate) ---
.PHONY: edge5
edge5:
> $(PY) scripts/tune_edge_rule.py

# --- M6 extras ---
.PHONY: tunebase
tunebase:
> $(PY) scripts/tune_baseline.py
