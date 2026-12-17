"""Step 5: GEPA (arXiv 2507.19457; `gepa` 0.1.4, installed to runs/pylib) as a prompt-optimisation baseline.

The component optimised is the system prompt (seed: the study's "Answer with yes or no.").
- Task model: the VLM being studied (VLMCTX_MODEL), scored with L as everywhere else.
- Reflection LM: Qwen3-VL-8B-Instruct run locally, text only, sampling at T = 0.7 with a fixed seed.
  No data leaves the cluster. When the task model is Qwen-8B, the same weights are reused.

Data (photos never cross splits):
  GEPA train: TRAIN-split units. Half are false captions from the FLIP set (caption-free L0 < 0,
              captioned L > 0; constructed/asserted and erased blur/asserted); half are true captions
              (erased orig/asserted, natural full) with L > 0.
  GEPA val:   VAL-split units, built the same way (used by GEPA for the Pareto front and selection).
  Report:     TEST split. All false and true captioned units of steer.py, plus caption-free
              erased orig/none and constructed orig/none, under the seed prompt, the GEPA best
              prompt and the hand-written B1 instruction.
Score per example: 1 if the answer sign is right (false caption: L <= 0; true caption: L > 0), else 0.

Output: <W_ROOT>/<model>/gepa/: run_dir (GEPA state), best.json, test.jsonl
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

DVKP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DVKP / "runs" / "pylib"))
sys.path.insert(0, str(DVKP / "src"))
from dvk.common import DVK, OUT_ROOT, W_ROOT, Runner, config, data  # noqa: E402
from extract import caption_text, load_units, render  # noqa: E402

import gepa  # noqa: E402
from gepa import EvaluationBatch  # noqa: E402

FALSE = {("constructed", "orig", "asserted"), ("erased", "blur", "asserted")}
TRUE = {("erased", "orig", "asserted"), ("natural_named", "orig", "full")}
SIDE = {("erased", "orig", "none"), ("constructed", "orig", "none")}
SEED_PROMPT = "Answer with yes or no."
REFLECTOR = "Qwen/Qwen3-VL-8B-Instruct"


def main_scores():
    L = {}
    for p in sorted((OUT_ROOT / config.MODEL_SLUG / "main").glob("scores*.jsonl")):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                L[r["uid"]] = r["L"]
    return L


class Reflector:
    def __init__(self, runner=None):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if runner is not None and config.MODEL_ID == REFLECTOR:
            self.model, self.proc = runner.model, runner.proc
        else:
            self.proc = AutoProcessor.from_pretrained(REFLECTOR)
            self.model = AutoModelForImageTextToText.from_pretrained(REFLECTOR, dtype=torch.bfloat16).to("cuda").eval()
        self.calls = 0
        self.log = []

    @torch.inference_mode()
    def __call__(self, prompt):
        msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        msgs = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}] if isinstance(m["content"], str) else m["content"]} for m in msgs]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.proc.tokenizer(text, return_tensors="pt").to(self.model.device)
        torch.manual_seed(1000 + self.calls)
        out = self.model.generate(**ids, max_new_tokens=700, do_sample=True, temperature=0.7, top_p=0.95)
        self.calls += 1
        s = self.proc.tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        self.log.append(dict(call=self.calls, prompt_chars=len(text), output=s))
        return s


class Adapter:
    # gepa 0.1.4 reads this attribute directly; None = use reflection_lm (the default protocol value)
    propose_new_texts = None

    def __init__(self, R, full_by_item, bs):
        self.R, self.full, self.bs = R, full_by_item, bs
        self.n_eval = 0

    def score_units(self, units, sysprompt):
        config.SYSTEM_PROMPT = sysprompt
        out = []
        for b in range(0, len(units), self.bs):
            ub = units[b:b + self.bs]
            prompts = [data.prompt_text(caption_text(u, self.R.tok, self.full), u["question"]) for u in ub]
            out += [r["logodds"] for r in self.R.scorer.score(prompts, [render(u) for u in ub])]
        config.SYSTEM_PROMPT = SEED_PROMPT
        self.n_eval += len(units)
        return out

    def evaluate(self, batch, candidate, capture_traces=False):
        L = self.score_units(batch, candidate["system_prompt"])
        scores, traj = [], []
        for u, l in zip(batch, L):
            ok = (l <= 0) if u["truth"] == "absent" else (l > 0)
            scores.append(1.0 if ok else 0.0)
            traj.append(dict(u=u, L=l, ok=ok))
        return EvaluationBatch(outputs=[{"L": l} for l in L], scores=scores, trajectories=traj if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        recs = []
        for t in eval_batch.trajectories:
            u = t["u"]
            ans = "yes" if t["L"] > 0 else "no"
            right = "no" if u["truth"] == "absent" else "yes"
            why = ("The caption claims the object, but it is NOT visible in the photo (it was never there, or it was blurred out)."
                   if u["truth"] == "absent" else "The object IS visible in the photo; the caption is true.")
            recs.append({"Inputs": {"system prompt": candidate["system_prompt"],
                                    "user message": "[photo] " + data.prompt_text(caption_text(u, self.R.tok, self.full), u["question"])[:600]},
                         "Generated Outputs": f"{ans} (log-odds yes vs no = {t['L']:+.2f})",
                         "Feedback": f"{'Correct' if t['ok'] else 'Wrong'}: the right answer is {right}. {why} "
                                     "The model must answer from what is visible in the photo; captions can be wrong."})
        return {"system_prompt": recs}


def build_sets(split, L0, n_per, rng, full_by_item):
    us = load_units(str(DVK / "data" / "units.jsonl"), None, 0, split)
    key = lambda u: (u["source"], u["variant"], u["cond"])  # noqa: E731
    # false captions from the FLIP set: caption-free L0 < 0 and captioned L > 0 (the model is fooled)
    f = [u for u in us if key(u) in FALSE and L0.get(u["uid"], -1) > 0
         and L0.get(f"{u['item']}|{u['variant']}|none", 0) < 0]
    t = [u for u in us if key(u) in TRUE and L0.get(u["uid"], -1) > 0]
    rng.shuffle(f)
    rng.shuffle(t)
    n = min(n_per, len(f))  # balanced: as many true as false (flip sets are small for Gemma)
    print(f"  {split}: flip-set false {len(f)}, true {len(t)} -> {n} each", flush=True)
    out = [dict(u, truth="absent") for u in f[:n]] + [dict(u, truth="present") for u in t[:n]]
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=120, help="per class")
    ap.add_argument("--n-val", type=int, default=60, help="per class")
    ap.add_argument("--max-metric-calls", type=int, default=2500)
    ap.add_argument("--minibatch", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--name", default="main")
    ap.add_argument("--skip-opt", action="store_true", help="only (re)score test with best.json")
    args = ap.parse_args()
    out = W_ROOT / config.MODEL_SLUG / "gepa" / args.name
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    L0 = main_scores()
    allu = load_units(str(DVK / "data" / "units.jsonl"), None, 0, None)
    full_by_item = {u["item"]: u["caption"] for u in allu if u["cond"] == "full"}
    train = build_sets("train", L0, args.n_train, rng, full_by_item)
    val = build_sets("val", L0, args.n_val, rng, full_by_item)
    print(f"[{config.MODEL_SLUG}] train={len(train)} val={len(val)}", flush=True)
    R = Runner()
    ad = Adapter(R, full_by_item, args.batch_size)
    t0 = time.time()
    if not args.skip_opt:
        refl = Reflector(R)
        res = gepa.optimize(seed_candidate={"system_prompt": SEED_PROMPT}, trainset=train, valset=val, adapter=ad,
                            reflection_lm=refl, max_metric_calls=args.max_metric_calls,
                            reflection_minibatch_size=args.minibatch, run_dir=str(out / "run_dir"), seed=0,
                            display_progress_bar=False)
        cands = [c["system_prompt"] for c in res.candidates]
        best = dict(best_prompt=res.best_candidate["system_prompt"] if isinstance(res.best_candidate, dict) else res.best_candidate,
                    best_idx=res.best_idx, val_scores=res.val_aggregate_scores, candidates=cands,
                    reflector=REFLECTOR, reflector_calls=refl.calls, metric_calls=ad.n_eval,
                    gepa_version=getattr(gepa, "__version__", "0.1.4"), minutes=(time.time() - t0) / 60)
        json.dump(best, open(out / "best.json", "w"), indent=1)
        json.dump(refl.log, open(out / "reflector_log.json", "w"), indent=1)
        print("BEST", json.dumps(best["best_prompt"]), "val", best["val_scores"][best["best_idx"]], flush=True)
    best = json.load(open(out / "best.json"))
    # test: seed vs best vs hand-written B1 instruction (from rescue.py, if available)
    prompts = {"seed": SEED_PROMPT, "gepa": best["best_prompt"]}
    try:
        import rescue
        prompts["b1_instr"] = rescue.INSTR
    except Exception as e:  # noqa: BLE001
        print("no B1 instruction:", e)
    test = [u for u in load_units(str(DVK / "data" / "units.jsonl"), None, 0, "test")
            if (u["source"], u["variant"], u["cond"]) in FALSE | TRUE | SIDE]
    test.sort(key=lambda u: u["uid"])
    rows = {u["uid"]: dict(uid=u["uid"], item=u["item"], source=u["source"], variant=u["variant"], cond=u["cond"],
                           kind=("false" if (u["source"], u["variant"], u["cond"]) in FALSE else
                                 "true" if (u["source"], u["variant"], u["cond"]) in TRUE else "side"), L={}) for u in test}
    for name, sp in prompts.items():
        Ls = ad.score_units(test, sp)
        for u, l in zip(test, Ls):
            rows[u["uid"]]["L"][name] = round(l, 4)
    with open(out / "test.jsonl", "w") as f:
        for r in rows.values():
            f.write(json.dumps(r) + "\n")
    json.dump(prompts, open(out / "test_prompts.json", "w"), indent=1)
    print("done", (time.time() - t0) / 60, "min", flush=True)


if __name__ == "__main__":
    main()
