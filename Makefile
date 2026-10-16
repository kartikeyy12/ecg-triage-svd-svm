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
> @echo "target 'features' is not implemented yet (milestone M2/M3)"; exit 1
train:
> @echo "target 'train' is not implemented yet (milestone M4)"; exit 1
ablation:
> @echo "target 'ablation' is not implemented yet (milestone M4)"; exit 1
noise:
> @echo "target 'noise' is not implemented yet (milestone M5)"; exit 1
own:
> @echo "target 'own' is not implemented yet (milestone M6)"; exit 1
report:
> @echo "target 'report' is not implemented yet (milestone M7)"; exit 1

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
