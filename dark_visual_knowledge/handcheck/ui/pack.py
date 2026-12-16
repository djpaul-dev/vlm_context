"""Bundle the UI images into packs: rows sorted by (task,row), 35 rows per pack; each pack is a JSON
object {img_name: data URI}. Images re-encoded at max side 1200, JPEG q78. rows.json gets 'pack'."""
import json, base64, io
from pathlib import Path
from PIL import Image
S = Path(__file__).resolve().parent / "site"
rows = json.load(open(S / "rows.json"))
rows.sort(key=lambda r: (r["task"], r["row"]))
def enc(name):
    im = Image.open(S / name); im.thumbnail((1200, 1200)); b = io.BytesIO(); im.save(b, "JPEG", quality=78, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
for p in S.glob("pack*.json"): p.unlink()
tot = 0
for k in range(0, len(rows), 35):
    pk = {}
    for r in rows[k:k + 35]:
        r["pack"] = k // 35
        for f in ("img", "img2"):
            if r[f] and r[f] not in pk: pk[r[f]] = enc(r[f])
    out = S / f"pack{k // 35}.json"; json.dump(pk, open(out, "w")); tot += out.stat().st_size
    print(out.name, len(pk), out.stat().st_size // 1024, "KiB")
json.dump(rows, open(S / "rows.json", "w"), separators=(",", ":"))
print("total MiB", tot / 2**20)
