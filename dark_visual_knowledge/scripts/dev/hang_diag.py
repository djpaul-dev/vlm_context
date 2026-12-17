"""CPU diagnostic for the stalled InternVL steer test: time render() and the processor on the first unfinished units,
dumping Python stacks every 120 s if stuck."""
import faulthandler, json, sys, time
from pathlib import Path
faulthandler.dump_traceback_later(120, repeat=True)
DVK = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(DVK / "src"), str(DVK / "scripts")]
from dvk.common import config  # noqa: E402
from extract import load_units, render  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
uids = sys.argv[1:]
U = {u["uid"]: u for u in load_units(str(DVK / "data" / "units.jsonl"), None, 0, "test")}
proc = AutoProcessor.from_pretrained(config.MODEL_ID)
for uid in uids:
    u = U[uid]
    t = time.time(); img = render(u); print(uid, "render", round(time.time() - t, 2), "s", getattr(img, "size", None), flush=True)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "There is a bathroom. Question: Is there a bathroom in this image?"}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    t = time.time(); x = proc(text=[text], images=[[img]], return_tensors="pt"); print(uid, "proc", round(time.time() - t, 2), "s", {k: tuple(v.shape) for k, v in x.items()}, flush=True)
print("DIAG OK")
