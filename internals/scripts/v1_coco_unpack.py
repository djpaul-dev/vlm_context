"""V1 Stage 2: unpack the two COCO archives and count what is in them. Run by 03_coco_download.sh:

    python -I -B internals/scripts/v1_coco_unpack.py ~/vlm_context_data/coco

Takes 5,000 JPEGs from val2017.zip into val2017/, and instances_val2017.json and captions_val2017.json
into annotations/. Every other member is left in the archive. Member names are checked against a fixed
pattern before anything is written. Writes manifest.json (counts, sizes, sha256) and deletes the zips.
"""
import hashlib
import json
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

dest = Path(sys.argv[1]).resolve()
WANT_JSON = ("instances_val2017.json", "captions_val2017.json")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def take(z, member, out):
    tmp = out.with_name(out.name + ".part")
    with z.open(member) as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    assert tmp.stat().st_size == z.getinfo(member).file_size, member
    tmp.replace(out)


man = json.loads((dest / "manifest.json").read_text()) if (dest / "manifest.json").exists() else {"archives": {}}
if not (dest / ".images_ok").exists():
    zp = dest / "zip_images" / "val2017.zip"
    man["archives"][zp.name] = dict(bytes=zp.stat().st_size, sha256=sha256(zp), source="http://images.cocodataset.org/zips/val2017.zip")
    (dest / "val2017").mkdir(exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if re.fullmatch(r"val2017/\d{12}\.jpg", n)]
        other = [n for n in z.namelist() if n not in set(names) and not n.endswith("/")]
        print(f"{zp.name}: {len(names)} JPEGs, {len(other)} other files {other[:5]}")
        for n in names:
            out = dest / "val2017" / Path(n).name
            if not (out.exists() and out.stat().st_size == z.getinfo(n).file_size):
                take(z, n, out)
    assert len(names) == 5000, len(names)
    (dest / ".images_ok").touch()
if not (dest / ".annotations_ok").exists():
    zp = dest / "zip_annotations" / "annotations_trainval2017.zip"
    man["archives"][zp.name] = dict(bytes=zp.stat().st_size, sha256=sha256(zp),
                                    source="http://images.cocodataset.org/annotations/annotations_trainval2017.zip")
    (dest / "annotations").mkdir(exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        print(f"{zp.name}: {[n for n in z.namelist() if not n.endswith('/')]}")
        for n in WANT_JSON:
            take(z, f"annotations/{n}", dest / "annotations" / n)
    (dest / ".annotations_ok").touch()

jpgs = sorted(p.name for p in (dest / "val2017").iterdir())
inst = json.loads((dest / "annotations" / WANT_JSON[0]).read_text())
caps = json.loads((dest / "annotations" / WANT_JSON[1]).read_text())
files = {im["file_name"] for im in inst["images"]}
assert set(jpgs) == files, (len(jpgs), len(files), sorted(set(jpgs) ^ files)[:5])
assert {im["id"] for im in caps["images"]} == {im["id"] for im in inst["images"]}
assert all(im["file_name"] == f"{im['id']:012d}.jpg" for im in inst["images"])
man["counts"] = dict(
    images=len(inst["images"]), jpeg_files=len(jpgs), categories=len(inst["categories"]),
    supercategories=len({c["supercategory"] for c in inst["categories"]}), instance_annotations=len(inst["annotations"]),
    crowd_annotations=sum(a["iscrowd"] for a in inst["annotations"]),
    images_with_an_instance=len({a["image_id"] for a in inst["annotations"]}),
    captions=len(caps["annotations"]), images_with_a_caption=len({a["image_id"] for a in caps["annotations"]}))
man["files"] = {f"annotations/{n}": dict(bytes=(dest / "annotations" / n).stat().st_size, sha256=sha256(dest / "annotations" / n)) for n in WANT_JSON}
man["jpeg_bytes"] = sum((dest / "val2017" / n).stat().st_size for n in jpgs)
man["done"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
(dest / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
print(json.dumps(man, indent=1))
c = man["counts"]
assert (c["images"], c["categories"], c["captions"]) == (5000, 80, 25014), c
for d in ("zip_images", "zip_annotations"):
    if (dest / d).exists():
        shutil.rmtree(dest / d)
print("COCO DOWNLOAD OK")
