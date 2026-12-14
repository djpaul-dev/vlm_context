import rescue, extract
from dvk.common import DVK
v = rescue.visual_units("val,test"); print("visual units", len(v))
u = v[5]; im = rescue.render_visual(u); print(u["uid"], im.size)
for x in v[:12]:
    rescue.render_visual(x)
us = extract.load_units(DVK / "data" / "units.jsonl", split="val,test"); us=[x for x in us if x["variant"] in ("orig","blur")]
print("text units", len(us)); print(rescue.see_question("a red barn"), "|", rescue.see_question("cars"))
