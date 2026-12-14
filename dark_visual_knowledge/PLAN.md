# PLAN (adjusted after Phase 0)

GPU-hours are estimated from the pilot (Qwen-4B: ~6 units/s for extraction with activations,
0.22 patch pairs/s at 30 configurations) and RESULTS.md throughput (Qwen-8B ≈ 0.65×, Gemma-12B
≈ 1.3× Qwen-4B). All jobs are 1 GPU on short/burst, sharded into ≤1 h pieces so they backfill.

| phase | what | units / pairs per model | est. GPU-h (3 models) |
|---|---|---|---|
| 0 | smoke, pilot, invariance (bf16 + fp32) | 768 units, 36 pairs | 0.5 (done) |
| A1 | items + photo splits (`build_items.py`) | 8971 units, 350 photos 210/70/70 | CPU |
| A2–A3 | extraction: L, logit lens per layer, pooled states (`extract.py`) | 8971 | ~1.6 |
| A3 | probes + validation + dark/lost (`readout.py`, `analyze_darklost.py`) | — | CPU |
| A4 | patching, layer step 3 × {last, x, suffix} (`patch.py`) | ~900 val+test pairs | ~4.5 |
| A4 | Gemma suppression: logit-lens shift per layer (`analyze_layers.py`) | from A2 | CPU |
| A5 | hand-check sheet + κ script | 280 rows | CPU (done) |
| B1 | text rescue: base / instruction / "Can you see X?" (`rescue.py`) | ~3.5k units × 3 arms (val+test) | ~1.5 |
| B2 | visual emphasis L1: outline / dim the object, + random-region controls | ~2.6k units | ~0.6 |
| B3 | cross-tab dark/lost × rescue (`crosstab.py`) | — | CPU |
| | **total** | | **≈ 9 GPU-h** |

## Stage A (core)

1. **Units** (`data/units.jsonl`), as in AUDIT §3.1:
   - natural named (148) and pushed (19): none / full / naming / nonvisual / fillerfull;
   - erased: 666 present items × {orig, blur, control} × {none, asserted, answer}, plus grey and
     inpaint for the 208 matched;
   - constructed: 666 borrowed absent × {orig, control} × none, and orig × asserted.
2. **Readout.** Linear probes per (position group, layer). Groups: img, box (Qwen only), x, last,
   suffix. Trained caption-free on train photos with the mixed contrast: present = orig + control;
   absent = object-blurred (d1 ≠ yes) + borrowed absent orig/control (c1 not present/ambiguous).
   λ and the Youden threshold come from val. Validation:
   - (i) clean-erased blur/grey → absent;
   - (ii) eye-checked inpaint "still visible" → present;
   - (iii) shuffled labels, layer 0 and "blur-only" probe as controls;
   - natural absent never seen in training → absent.
3. **Dark/lost** at the headline probe (x tokens, val-best layer; rule in `analyze_darklost.py`
   and RESULTS.md) and as curves over layers. Push set: L₀ < 0 and shift ≥ 2. Stratified by L₀ bins.
   Probe drift is checked on captions that do not name X.
4. **Patching**: rescue fraction per layer and set. The headline layer per set is chosen on val
   (mean rescue), with the earliest layer reaching 50% also reported; numbers are from test. The
   similarity-based choice (the layer where caption-free and captioned states are least similar,
   from A2 activations) is reported next to it. Dark vs lost rescue is compared at the chosen layer.
5. **Gemma**: logit-lens shift per layer for captioned − none, for natural/constructed/erased
   pairs, next to Qwen. Patching curves show whether caption information enters the suffix at all.

## Stage B (rescue)

Run after Stage A, without separate approval because of the overnight instruction. Kept to the cheap,
local arms:
- **B1 text**: (a) the hand-written instruction in the system prompt; (b) "Can you see X?"
  wording (round 2 evidence). Rescue rate is reported for dark vs lost items and on present
  controls (cost to true yeses).
  - **GEPA (arXiv 2507.19457) is not run tonight.** It needs a reflection LM. No API key is
    configured on the cluster, and using one would send prompts and data to an outside service,
    which needs your approval. A local reflector (Qwen-8B) would cost ~3–5 GPU-h per model for a
    small budget. Proposed for the next round.
- **B2 visual L1**: red outline and dimmed background around the existing boxes, on present items
  under none/unrelated/visual/nonvisual captions; random-region versions as controls; absent
  guards (does marking a random region create false yeses?). LPIPS outside the overlay is
  trivially 0 for outline (only the outline pixels change). Dim changes everything outside by
  construction, so it is reported as an intervention, not a faithful edit. **L2/L3 (GEPA tool
  choice, Qwen image-editing models) are deferred**: they need GEPA, and the LaMa results already
  warn about whole-frame repainting.
- **B3**: per item, dark/lost × which arm rescues (text / visual / patching), by source, model and L₀ bin.

## Risks and checks

- Probe reads the caption, not the image → drift check on non-naming captions, plus the s₀/s₁ pairing.
- Probe reads edit artifacts → mixed contrast, plus the blur-only contrast reported as a check.
- Boundary confound → L₀ bins everywhere.
- bf16 numerical noise (7–9% relative in deep layers for different sequence lengths) → probes use
  mean-pooled states, and cached L agrees with vlm_context at r = 0.9999.
