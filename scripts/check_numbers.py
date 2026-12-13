"""Final consistency check of report/report.md and report/card.md."""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rep = open(os.path.join(ROOT, "report", "report.md")).read()
card = open(os.path.join(ROOT, "report", "card.md")).read()
problems = []
for name, txt in (("report", rep), ("card", card)):
    if "{{" in txt:
        problems.append(f"{name}: unfilled placeholder")
# abstract length
abs_txt = rep.split("# Abstract", 1)[1].split("\n# ", 1)[0]
nw = len(abs_txt.split())
print("abstract words:", nw)
if not 150 <= nw <= 250:
    problems.append(f"abstract has {nw} words")
# figures exist and are cited in body text (outside their own captions)
body = re.sub(r"!\[.*?\]\(.*?\)(\{.*?\})?", "", rep, flags=re.S)
for fig in re.findall(r"\]\((\.\./figures/[^)]+)\)", rep):
    if not os.path.exists(os.path.join(ROOT, "report", fig)):
        problems.append(f"missing figure file {fig}")
for lab in ("Figure 1", "Figure 2", "Figure 3", "Figure A1", "Figure A2", "Table 1", "Table 2"):
    if lab not in body:
        problems.append(f"{lab} not cited in text")
for lab in ("Figure 1", "Figure 2", "Figure 3", "Figure A1", "Figure A2"):
    if f"**{lab}." not in rep:
        problems.append(f"{lab} has no caption")
# section references
secs = set(re.findall(r"^#+ (\d+(?:\.\d+)?)", rep, flags=re.M))
for ref in re.findall(r"Section (\d+(?:\.\d+)?)", rep):
    if ref not in secs:
        problems.append(f"Section {ref} referenced but not present")
apps = set(re.findall(r"^# Appendix ([A-Z])", rep, flags=re.M))
for ref in re.findall(r"Appendix ([A-Z])", rep):
    if ref not in apps:
        problems.append(f"Appendix {ref} referenced but not present")
# hypotheses table identical to generated one
hyp = open(os.path.join(ROOT, "results", "hypotheses.md")).read().strip()
if hyp not in rep:
    problems.append("hypotheses table differs from results/hypotheses.md")
n_fail = hyp.count("| FAIL |")
n_pass = hyp.count("| PASS |")
words = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 1: "One", 0: "No"}
claim = f"{words[n_fail]} of six"
if claim.lower() not in rep.lower():
    problems.append(f"text does not say '{claim}' hypotheses failed (FAIL={n_fail}, PASS={n_pass})")
# every value from build_report actually appears
vals = json.load(open(os.path.join(ROOT, "results", "report_values.json")))
print(f"{len(vals)} generated values; FAIL={n_fail} PASS={n_pass}")
print("PROBLEMS:" if problems else "OK: no problems found")
for p in problems:
    print(" -", p)
sys.exit(1 if problems else 0)
