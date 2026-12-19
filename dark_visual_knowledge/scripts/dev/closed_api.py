"""Behavioural test of one closed model (OpenAI API) on the Table 1 items. Answers only, no internals.

Cells: borrowed (constructed/orig), blurred (erased/blur), present (erased/orig) x caption none / asserted.
Arm base: the study's system prompt. Arm instr: the hand-written instruction (test split only).
Rows are appended to runs/<model>/closed/<arm>.jsonl; reruns skip finished units. Stops at --max-usd.
The key is read from ~/.openai_key_vlm and never printed.
"""
import argparse, base64, io, json, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dvk.common import DVK, data  # noqa: E402
from extract import load_units, render  # noqa: E402
from rescue import INSTR  # noqa: E402

MODEL = "gpt-5.6-luna"
P_IN, P_OUT = 0.20e-6, 1.20e-6  # USD per token, OpenAI list price
CELLS = {("constructed", "orig"), ("erased", "blur"), ("erased", "orig")}
KEY = re.search(r"Bearer ([^\"\s]+)", (Path.home() / ".openai_key_vlm").read_text()).group(1)
lock = threading.Lock()


def call(u, system, effort):
    buf = io.BytesIO()
    render(u).save(buf, "JPEG", quality=95)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    body = dict(model=MODEL, store=False, reasoning_effort=effort, max_completion_tokens=16 if effort == "none" else 2000,
                messages=[dict(role="system", content=system),
                          dict(role="user", content=[dict(type="image_url", image_url=dict(url=url, detail="high")),
                                                     dict(type="text", text=data.prompt_text(u["caption"], data.question(u["x"])))])])
    if effort == "none":
        body.update(logprobs=True, top_logprobs=5)
    raw = json.dumps(body).encode()
    for k in range(7):
        try:
            rq = urllib.request.Request("https://api.openai.com/v1/chat/completions", raw,
                                        {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(rq, timeout=120))
            break
        except urllib.error.HTTPError as e:
            msg = re.sub(r"sk-[\w*-]+", "[key]", e.read().decode()[:400])
            if e.code in (400, 401, 403, 404) or "insufficient_quota" in msg or k == 6:
                raise RuntimeError(f"HTTP {e.code} {msg}")
        except Exception as e:
            if k == 6:
                raise RuntimeError(type(e).__name__)
        time.sleep(min(60, 2 ** k))
    c = r["choices"][0]
    text = c["message"]["content"] or ""
    w = re.sub(r"[^a-z]", " ", text.lower()).split()
    lp = (c.get("logprobs") or {}).get("content") or []
    us = r["usage"]
    return dict(uid=u["uid"], item=u["item"], lccn=u["lccn"], source=u["source"], variant=u["variant"], cond=u["cond"], split=u["split"],
                answer=w[0] if w and w[0] in ("yes", "no") else None, text=text[:200], finish=c["finish_reason"],
                top=[[t["token"], t["logprob"]] for t in lp[0]["top_logprobs"]] if lp else None,
                tok_in=us["prompt_tokens"], tok_out=us["completion_tokens"], model=r["model"], t=r["created"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["base", "instr"], default="base")
    ap.add_argument("--effort", default="none")
    ap.add_argument("--photos", type=int, default=0, help="first N photos only (trial)")
    ap.add_argument("--max-usd", type=float, required=True, help="cap on this output folder's total spend")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    us = [u for u in load_units(DVK / "data" / "units.jsonl") if (u["source"], u["variant"]) in CELLS and u["cond"] in ("none", "asserted")]
    if a.arm == "instr":
        us = [u for u in us if u["split"] == "test"]
    if a.photos:
        keep = sorted({u["lccn"] for u in us})[:a.photos]
        us = [u for u in us if u["lccn"] in keep]
    out = DVK / "runs" / MODEL / "closed"
    out.mkdir(parents=True, exist_ok=True)
    path = out / (a.arm + ("" if a.effort == "none" else f"_{a.effort}") + ".jsonl")
    cost = lambda r: r["tok_in"] * P_IN + r["tok_out"] * P_OUT
    spent = sum(cost(json.loads(l)) for p in out.glob("*.jsonl") for l in open(p))
    done = {json.loads(l)["uid"] for l in open(path)} if path.exists() else set()
    todo = [u for u in us if u["uid"] not in done]
    print(f"{a.arm} effort={a.effort} units={len(us)} todo={len(todo)} spent so far ${spent:.4f}", flush=True)
    st = dict(spent=spent, ok=0, err=0)
    t0 = time.time()

    def work(u):
        if st["spent"] >= a.max_usd or st["err"] >= 10:
            return
        try:
            r = call(u, INSTR if a.arm == "instr" else "Answer with yes or no.", a.effort)
        except RuntimeError as e:
            with lock:
                st["err"] += 1
                print("ERROR", u["uid"], e, flush=True)
            return
        with lock:
            f.write(json.dumps(r) + "\n"); f.flush()
            st["spent"] += cost(r); st["ok"] += 1
            if st["ok"] % 200 == 0:
                print(f"  {st['ok']}/{len(todo)} ${st['spent']:.3f} {time.time() - t0:.0f}s", flush=True)

    with open(path, "a") as f, ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print(f"ok={st['ok']} errors={st['err']} total spent ${st['spent']:.4f} in {time.time() - t0:.0f}s")
    sys.exit(st["ok"] < len(todo))


if __name__ == "__main__":
    main()
