
## 26. More models on the larger set: Gemma-4-12B, Gemma-4-E4B, InternVL3-8B, Qwen2.5-VL-3B (2026-12-24, afternoon, unsupervised)

Rules: LOG.md "2026-12-24 (afternoon)", written before the runs: same units, splits, absent check, probe and report rules as
section 25; Gemma models with eager attention (as in all earlier Gemma numbers), InternVL3-8B with SDPA (as before). Blur
ablation (noblur350, mixed350) for the three models that have blur-era activations from sections 1-24. The tables of section
25 are regenerated below with all eight models (`runs/scale/report.md`, `runs/scale/shift.md`); rows for the four models of
section 25 are unchanged.

**Findings.**

1. **Answers.** "There is a X." raises the yes rate on absent X (test photos) in every model: Gemma-4-12B 7.1% -> 9.7%
   (median shift on absent X -2.50, the negative push of section 5 again), Gemma-4-E4B 9.0% -> 32.3%,
   Qwen2.5-VL-3B 10.0% -> 51.3%, InternVL3-8B 7.7% -> 13.1%. The five models of the original table keep the same order of the
   increase (E4B > Qwen3-8B > Qwen3-4B > InternVL > Gemma-12B) as on the 350 photos; baselines are lower because the SAM3 absent check
   removes borrowed objects that are visible. Size matters within Qwen2.5: the 3B is the most swayed model tested, the 7B the
   least swayed (7.2%; Gemma-4-12B 9.7%).
2. **No-blur probes work in every model:** test AUC 0.952-0.972 at the X tokens (shuffled labels 0.48-0.51).
3. **The probe dependence of section 25 is general, and largest in Gemma-4-E4B and InternVL3-8B.** Push dark share (TEST) with the all-train
   no-blur probe / the original-350 no-blur probe / the old blur probe: Gemma-4-E4B 21% / 68% / 83%, Gemma-4-12B
   40% / 51% / 67% (push set only 57 test items), InternVL3-8B 14% / 85% / 90%. The caption moves the all-train probe's reading by 0.76 of
   the present/absent gap in E4B and 0.55 in InternVL (blur probes: 0.19 and 0.08), and in E4B the same-caption AUC drops more than elsewhere (0.914
   vs 0.952 without a caption; blur probe 0.931 vs 0.938).
4. **Consequence for the paper.** Its statements that Gemma-4-E4B's "reading does not move toward 'present' at all" and that
   its "internal reading stays the most stable" (section 6, Discussion, Figure 1 caption) hold for the probe used there (blur
   contrast, 210 training photos). With a probe trained on 5,684 unedited-photo units the E4B reading moves the most of all
   models. The paper's general framing (the caption shifts readings; the same-caption separation survives) holds in all eight
   models (same-caption AUC with the all-train probe 0.957-0.966, except Gemma-4-E4B 0.914 and Qwen2.5-VL-3B 0.932).

**Caveats.** As in section 25. Gemma-4-12B and Qwen2.5-VL-7B have small push sets (57 and 54 test items), so their dark
shares are imprecise. InternVL3-8B splits each photo into many image tiles and ran at 1.2 units/s (about 6 h).
