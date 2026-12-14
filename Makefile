# Reproduce everything from seeds. CPU-only, no root. See README.md for runtimes.
# WIKI_ZIP must point to the collusion.wiki export zip (verified against its SHA256SUMS).
PY ?= python3
WIKI_ZIP ?= data/raw/full-wiki-logs.zip
WIKI_URL = https://collusion.wiki/explorer/download/full-wiki-logs.zip
SENS = mach_med=4 m_H=20 m_H=180 s_H=1.0 s_H=2.0 m_op=15 m_op=240 \
       m_H=20,s_H=1.0 m_H=20,s_H=2.0 m_H=180,s_H=1.0 m_H=180,s_H=2.0
export PYTHONWARNINGS=ignore

.PHONY: all wiki sim posthoc sensitivity llm dataset figures hypotheses report check clean export

all: wiki sim posthoc sensitivity dataset figures hypotheses report check

wiki: data/calibration.pkl
$(WIKI_ZIP):
	mkdir -p data/raw && curl -sSL -o $(WIKI_ZIP) $(WIKI_URL)
data/calibration.pkl: $(WIKI_ZIP)
	$(PY) -I scripts/wiki_calibrate.py $(WIKI_ZIP)

sim: data/calibration.pkl
	$(PY) scripts/run_sim.py --scenario passive --variant empirical
	$(PY) scripts/run_sim.py --scenario probe --variant empirical
	$(PY) scripts/run_sim.py --scenario passive --variant tick --no-adaptive

sensitivity: data/calibration.pkl
	for s in $(SENS); do \
	  $(PY) scripts/run_sim.py --sensitivity --set $$s --tag sens_$$(echo $$s | tr ',=' '_-'); \
	done
	$(PY) scripts/run_sim.py --sensitivity --tag sens_default

llm:  # optional; needs DEEPSEEK_API_KEY in the environment
	$(PY) scripts/llm_arm.py --runs 15 --events 40
	$(PY) scripts/llm_eval.py

dataset: data/calibration.pkl
	$(PY) scripts/export_dataset.py

figures:
	$(PY) scripts/figures.py

hypotheses:
	$(PY) scripts/hypotheses.py

posthoc:
	$(PY) scripts/posthoc.py

report:  # needs pandoc and LibreOffice for the PDF
	$(PY) scripts/build_report.py
	$(PY) scripts/render_report.py

check:
	$(PY) scripts/check_numbers.py

export:  # shareable folder without private/ and raw data
	$(PY) scripts/make_export.py

clean:
	rm -rf results/* figures/* data/calibration.pkl data/simulated_traces.jsonl.gz
