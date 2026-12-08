"""Turn a '# %%' cell script into a Jupyter notebook (.ipynb).
Usage: python notebooks/make_notebook.py notebooks/eda_cells.py notebooks/eda.ipynb"""
import re
import sys
from pathlib import Path

import nbformat as nbf

src, out = Path(sys.argv[1]), Path(sys.argv[2])
nb = nbf.v4.new_notebook()
for block in re.split(r"^# %%", src.read_text(encoding="utf-8"), flags=re.M)[1:]:
    header, _, body = block.partition("\n")
    if "[markdown]" in header:
        lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body.strip().splitlines()]
        nb.cells.append(nbf.v4.new_markdown_cell("\n".join(lines)))
    else:
        nb.cells.append(nbf.v4.new_code_cell(body.strip()))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, out)
print(f"wrote {out} with {len(nb.cells)} cells")