"""report.md/card.md -> .docx (pandoc) -> compact layout (python-docx) -> .pdf (LibreOffice)."""
import os
import subprocess
import sys

from docx import Document
from docx.shared import Cm, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "report")


def compact(path, body_pt=10.5):
    d = Document(path)
    for s in d.sections:
        s.left_margin = s.right_margin = Cm(2.0)
        s.top_margin = s.bottom_margin = Cm(1.8)
    for st in d.styles:
        try:
            if st.type == 1 and st.font is not None:
                name = st.name.lower()
                if name.startswith("heading 1"):
                    st.font.size = Pt(14)
                elif name.startswith("heading 2"):
                    st.font.size = Pt(12)
                elif name == "title":
                    st.font.size = Pt(18)
                elif not name.startswith("heading"):
                    st.font.size = Pt(body_pt)
                pf = st.paragraph_format
                pf.space_after = Pt(4)
                if name.startswith("heading"):
                    pf.space_before = Pt(8)
        except Exception:  # noqa: BLE001
            pass
    for t in d.tables:
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(8.5)
    d.save(path)


for name in sys.argv[1:] or ["report", "card"]:
    md, dx = os.path.join(R, f"{name}.md"), os.path.join(R, f"{name}.docx")
    subprocess.run(["pandoc", md, "-o", dx, f"--resource-path={R}"], check=True, cwd=R)
    compact(dx, 10.5 if name == "report" else 10)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", R, dx],
                   check=True, cwd=R, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("rendered", name)
