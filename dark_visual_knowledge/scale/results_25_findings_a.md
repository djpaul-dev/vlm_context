
**Findings.**

1. **The false caption still raises wrong "yes" answers with 7.7 times as many present items (5,145 vs 666), and the Qwen generations differ a lot.**
   On test photos, "There is a X." raises the yes rate on absent X from 6.1% to 12.4% (Qwen3-VL-4B), 8.6% to 16.5%
   (Qwen3-VL-8B) and 9.2% to 25.7% (Qwen2-VL-7B), but only from 5.3% to 7.2% for Qwen2.5-VL-7B (median shift -0.09).
   So, for this caption, Qwen3 is less swayed than Qwen2 but more than Qwen2.5. Qwen2.5-VL-7B's push set is small
   (54 test items), so its dark/lost shares have wide intervals.
2. **Blur is not needed in probe training.** With borrowed absent objects at this scale, a probe trained only on
   original photos (present vs absent) reaches test AUC 0.969-0.976 at the X tokens in all four models (shuffled labels
   0.50-0.54), and calls 92% of present / 6-7% of absent test items present (Qwen3). The blur confound of section 2
   cannot arise because no training image is edited.
3. **The dark share is not a stable number; the same-caption separation is.** With X tokens at the val-best layer, the
   push-set dark share (TEST) for Qwen3-VL-4B is 61% with the all-train no-blur probe (5,684 units), 84% with a random
   702-unit subset, 81% with the original-350 photos (697 units), and 87% with the old blur contrast on those photos.
   The size control (random 702 / 1,402 / 2,800 units: 84% / 68% / 73%) shows this is mostly training size and the
   chosen layer (21 vs 22), not the original 350 photos. Qwen3-VL-8B behaves the same (71% / 79% / 87%). Restricting
   present items to SAM3-verified ones gives 60% (4B, from 61%) and 65% (8B, from 71%). What moves is how far the caption shifts the probe
   reading relative to the present/absent gap: 0.38 of the gap for the large 4B probe vs 0.18 for the blur probe. What
   does not move is the separation under the same caption: present vs absent X both with "There is a X." gives probe AUC
   0.957-0.968 in every variant and model (no caption 0.960-0.976), and the answer score L gives 0.953-0.961. This
   repeats section 24 on the larger set: **the caption mostly shifts readings toward "present"; the difference between
   visible and absent objects survives.** The section-3 headline "about three quarters of borrowed objects stay dark"
   holds only for small or blur-trained probes and should not be quoted as a fixed quantity.
4. **Older models.** Qwen2-VL-7B loses more: dark share 34% [29, 38] at the X tokens (caption shift 0.57 of the gap).
   Qwen2.5-VL-7B's probe readings move as much as Qwen3's (0.44 of the gap) although its answers barely move; this suggests that in
   that model something after the middle layers keeps the answer at "no".
