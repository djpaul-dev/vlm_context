"""CPU self-test: gepa.optimize with an adapter shaped like gepa_run.Adapter (class attr propose_new_texts=None)
and a fake reflection LM. Passes if at least one new candidate is proposed and accepted."""
import sys
sys.path.insert(0, "runs/pylib")
import gepa
from gepa.core.adapter import EvaluationBatch


class A:
    propose_new_texts = None

    def evaluate(self, batch, cand, capture_traces=False):
        sc = [1.0 if "careful" in cand["system_prompt"] else 0.0 for _ in batch]
        return EvaluationBatch(outputs=[{} for _ in batch], scores=sc, trajectories=[{} for _ in batch] if capture_traces else None)

    def make_reflective_dataset(self, cand, eb, comps):
        return {c: [{"Inputs": "x", "Generated Outputs": "yes", "Feedback": "wrong"}] for c in comps}


calls = []
def lm(prompt):
    calls.append(prompt)
    return "```\nBe careful. Answer with yes or no.\n```"

data = [{"i": i} for i in range(6)]
r = gepa.optimize(seed_candidate={"system_prompt": "Answer with yes or no."}, trainset=data, valset=data, adapter=A(),
                  reflection_lm=lm, max_metric_calls=40, reflection_minibatch_size=3, seed=0)
print("reflector calls", len(calls), "best", r.best_candidate, "score", r.val_aggregate_scores[r.best_idx])
assert len(calls) > 0 and "careful" in r.best_candidate["system_prompt"]
print("SELFTEST OK")
