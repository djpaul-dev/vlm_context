"""Build the labelling UI's data: rows.json + resized JPEGs (max side 1400, q82) under handcheck/ui/site/.
Reads the BLIND sheet only (no current labels reach the UI)."""
import csv, json, hashlib
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
SHEET = HERE.parent / "handcheck_sheet_blind.tsv"
SITE = HERE / "site"
(SITE / "img").mkdir(parents=True, exist_ok=True)


def conv(p):
    if not p:
        return ""
    name = hashlib.sha1(p.encode()).hexdigest()[:12] + ".jpg"
    out = SITE / "img" / name
    if not out.exists():
        im = Image.open(p).convert("RGB")
        im.thumbnail((1400, 1400))
        im.save(out, "JPEG", quality=82, optimize=True)
    return "img/" + name


rows = []
for r in csv.DictReader(open(SHEET), delimiter="\t"):
    rows.append(dict(row=int(r["row"]), task=r["task"], ref=r["ref"], img=conv(r["image"]), img2=conv(r["image2"]),
                     question=r["question"], context=r["context"], labels=r["labels"].split("/")))
rows.sort(key=lambda x: (x["task"], x["row"]))
json.dump(rows, open(SITE / "rows.json", "w"), separators=(",", ":"))
print(len(rows), "rows;", len(list((SITE / "img").glob("*.jpg"))), "images;",
      sum(f.stat().st_size for f in (SITE / "img").glob("*.jpg")) // 1024, "KiB")
