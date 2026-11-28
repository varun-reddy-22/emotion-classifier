"""Execute the notebook in place, with outputs, and report any cell failure."""
import sys, time
import nbformat
from nbclient import NotebookClient

path = "fer2013_fear_sadness_study.ipynb"
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=5400, kernel_name="python3",
                        resources={"metadata": {"path": "."}})
t0 = time.time()
try:
    client.execute()
finally:
    nbformat.write(nb, path)

bad = 0
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    for out in cell.get("outputs", []):
        if out.output_type == "error":
            bad += 1
            print(f"\n=== ERROR in cell {i} ({out.ename}: {out.evalue})")
            print("\n".join(out.traceback[-12:]))
print(f"\nexecuted in {(time.time()-t0)/60:.1f} min; {bad} failing cells")
sys.exit(1 if bad else 0)
