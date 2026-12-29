# Subspace-level interpretability methods for testing whether caption information and visual-presence information are disjoint (H1) or overlapping (H2)

Scope and conventions. H1 means caption and visual-presence information sit in disjoint or orthogonal subspaces. H2 means the caption overwrites only part of the presence subspace. The planned experiments are:
- (E1) project out a top-k caption-shift subspace and re-test a linear presence probe;
- (E2) build INLP-style presence subspaces and compute principal angles to the caption-shift subspace;
- (E3) subspace activation patching of only the caption-shift or presence component, from a no-caption run into a captioned run.

Citation verification. Titles, authors, arXiv ids and arXiv-listed comments were checked in this session against the arXiv API (export.arxiv.org) and the arXiv abs/html pages. Where a venue is stated only from memory and was not confirmed in this session, it is marked **[venue not verified]**. Numbers come from the abstracts or from the paper text I fetched (arXiv HTML), and each is cited inline.

---

## 1. Subspace activation patching, the "interpretability illusion", the reply, and 2024–2026 follow-ups and controls

### Takeaway
Makelov, Lange and Nanda show a failure mode. A 1-D subspace patch can reproduce a feature-change effect by combining two parts: a component that varies with the concept but is causally disconnected (it lies in the kernel of the downstream weights), and a component that is "dormant" (causally connected but constant on-distribution). The patch then shows an effect that the model's own computation never uses. Wu, Geiger et al. reply that this definition also flags desirable explanations, and that the observed illusions come from overfitting, missing held-out data and the FLDD metric. For E3 the practical upshot is the same either way:
- report rowspace/nullspace-decomposed patches;
- report full-vector and random-subspace baselines;
- use held-out splits and logit-difference/KL metrics.

Without these, a successful "presence-component" patch cannot be read as evidence for H1 or H2.

### Cited Findings
**Makelov, Lange, Nanda. "Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching."** arXiv:2311.17030. ICLR 2024 (ICLR virtual poster 19100). arXiv comment: NeurIPS 2023 ATTRIB workshop. Sources: [arXiv](https://arxiv.org/abs/2311.17030), [ICLR poster](https://iclr.cc/virtual/2024/poster/19100).

- **Claim.** "even if a subspace intervention makes the model's output behave as if the value of a feature was changed, this effect may be achieved by activating a dormant parallel pathway leveraging another subspace that is causally disconnected from model outputs" — [arXiv abstract](https://arxiv.org/abs/2311.17030)
- **Mechanism.** Patching a unit direction v from prompt A into prompt B adds (p_A − p_B)·v. The illusion is v = (v_disconnected + v_dormant)/√2:
  - v_disconnected lies in ker W_out. It varies with the concept but has no downstream effect.
  - v_dormant is nearly constant across prompts but can move outputs.
  - Patching either component alone does nothing. The variation in the disconnected part "activates" the dormant part.

  — [arXiv HTML v2](https://arxiv.org/html/2311.17030v2)
- **IOI in GPT-2 small (Table 1; FLDD / interchange accuracy).**

  | Patch | FLDD | Interchange accuracy | Reading |
  |---|---|---|---|
  | Full MLP8 | −8% | 0% | |
  | v_MLP | 46.7% | 4.2% | illusory |
  | v_MLP, rowspace only | 13.5% | 0.2% | illusory |
  | v_MLP, nullspace only | 0% | 0% | illusory |
  | v_resid | 140.7% | 74.8% | non-illusory |
  | v_resid, rowspace only | 127.5% | 63.1% | non-illusory |
  | v_resid, nullspace only | 13.9% | 0.4% | non-illusory |

  Two further points:
  - The illusion persists with 100-dimensional subspaces.
  - It persists even with random MLP weights.

  — [arXiv HTML v2](https://arxiv.org/html/2311.17030v2)
- **Factual recall.** DAS finds illusory 1-D patches that steer toward false completions, and the effect vanishes when the disconnected component is removed. Rank-1 ROME edits are approximately equivalent to 1-D subspace interventions in middle layers of GPT2-XL. The paper offers this as an explanation of the localization/editing mismatch. — [arXiv abstract](https://arxiv.org/abs/2311.17030); [arXiv HTML v2](https://arxiv.org/html/2311.17030v2)
- **Evidence the paper uses to argue a subspace is faithful:**
  - the rowspace-only patch keeps most of the effect;
  - patching the full component does not reproduce the subspace effect;
  - the direction aligns with a gradient direction (cos(v_resid, v_grad) ≈ 0.78, versus ≈ 0.03 for random vectors);
  - most of the norm is in the downstream-relevant subspace (91% and 98%);
  - upstream writers are identified;
  - held-out names and templates are used;
  - FLDD is preferred over interchange accuracy alone.

  The residual stream at the final token is "a full bottleneck", so there the rowspace of the downstream readers (the name-mover queries) stands in for a nullspace. — [arXiv HTML v2](https://arxiv.org/html/2311.17030v2)

**Wu, Geiger, Huang, Arora, Icard, Potts, Goodman. "A Reply to Makelov et al. (2023)'s 'Interpretability Illusion' Arguments."** arXiv:2401.12631 (Jan 2024, unrefereed reply). Source: [arXiv](https://arxiv.org/abs/2401.12631).

- **Claim.** The illusion definition also rejects intuitive explanations. In the toy network, the "correct" direction [0,0,1] has a nullspace component, so it is flagged: rowspace-only patching "retains only 20%" of the effect. Unless inputs are orthogonal to the nullspace, such "illusions" are inevitable, a "simple fact about the geometry of representations". — [arXiv HTML](https://arxiv.org/html/2401.12631v1)
- **Artifacts they blame:**
  - Factual-recall directions were trained on a single fact pair with no held-out data ("This is not an experimental design that we would endorse").
  - FLDD "can be brought arbitrarily close to 100% with no effect whatsoever on counterfactual behavior".
  - Activation-distribution plots cannot establish causal claims.

  Their IOI replication: residual block output reaches 70% IIA and MLP activations reach 4%, which they read as "a failure to find any relevant structure". — [arXiv HTML](https://arxiv.org/html/2401.12631v1)
- **Recommendations:**
  - train on many examples and evaluate on disjoint held-out sets;
  - align against non-trivial high-level models;
  - prefer logit-difference/KL metrics.

  They do not discuss random-subspace baselines. — [arXiv HTML](https://arxiv.org/html/2401.12631v1)

**Huang, Hahn. "Decomposing Representation Space into Interpretable Subspaces with Unsupervised Learning."** arXiv:2508.01916. ICLR 2026 (arXiv comment). Sources: [arXiv](https://arxiv.org/abs/2508.01916), [ICLR poster](https://iclr.cc/virtual/2026/poster/10009416).

- **Method.** Neighbor distance minimization (NDM) learns an orthogonal rotation and a partition into non-basis-aligned subspaces without supervision.
- **Results.** Subspaces correspond to circuit variables in GPT-2. At 2B scale it finds "separate subspaces mediating context and parametric knowledge routing". — [arXiv abstract](https://arxiv.org/abs/2508.01916)
- **Relation to the illusion.** A search summary (not read in full) says NDM picks partitions that reduce dependence between subspaces instead of maximizing patching effect, which sidesteps the illusion. **[detail not verified from full text]** — [ICLR 2026 PDF via search](https://proceedings.iclr.cc/paper_files/paper/2026/file/544242770e8333875325d013328b2079-Paper-Conference.pdf)

**Sutter, Minder, Hofmann, Pimentel. "The Non-Linear Representation Dilemma: Is Causal Abstraction Enough for Mechanistic Interpretability?"** arXiv:2507.08802. NeurIPS 2025 Spotlight (arXiv comment). Source: [arXiv](https://arxiv.org/abs/2507.08802).

- **Claim.** With unrestricted (non-linear) alignment maps, "any neural network can be mapped to any algorithm".
- **Evidence.** Randomly initialized LMs reach 100% interchange-intervention accuracy on IOI. — [arXiv](https://arxiv.org/abs/2507.08802)

**Méloux, Dirupo, Portet, Peyrard. "The Dead Salmons of AI Interpretability."** arXiv:2512.18792. NeurIPS 2026 Oral (arXiv comment). Source: [arXiv](https://arxiv.org/abs/2512.18792).

- **Claim.** Probing, SAEs and "even causal analyses can produce plausible-looking explanations for randomly initialized neural networks".
- **Recommendation.** Treat interpretability outputs as statistical estimators, tested against explicit alternative hypotheses with quantified uncertainty. — [arXiv](https://arxiv.org/abs/2512.18792)

**Zhang, Nanda. "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods."** arXiv:2309.16042. ICLR 2024. Source: [arXiv](https://arxiv.org/abs/2309.16042).

- **Claim.** Different metrics and corruption methods "could lead to disparate interpretability results". The paper gives best-practice recommendations. — [arXiv](https://arxiv.org/abs/2309.16042)

**Geng et al. "Are We Recovering Mechanisms? Objective-Level Recovery Gaps in Mechanistic Interpretability."** arXiv:2610.02098 (2026 preprint). Source: [arXiv](https://arxiv.org/abs/2610.02098).

- **Claim.** Intervention-based faithfulness suffers from "context distortion".
- **Evidence.** KL faithfulness under resampling prefers the behaviorally worse circuit in 13.2–24.4% of candidate pairs. — [arXiv](https://arxiv.org/abs/2610.02098)
- **Caveat.** This is about circuits, not subspaces. It is a general caution that patched-out context changes the regime in which the kept components operate.

**Hase, Bansal, Kim, Ghandeharioun. "Does Localization Inform Editing?"** arXiv:2301.04213. NeurIPS 2023 Spotlight. Source: [arXiv](https://arxiv.org/abs/2301.04213).

- **Claim.** Causal-tracing localization does "not provide any insight into which model MLP layer would be best to edit". Makelov et al. explain this through the illusion. — [arXiv](https://arxiv.org/abs/2301.04213)

### Inferences
- **H1 vs H2.** Suppose patching the no-caption "presence component" into a captioned run restores the visual answer. That shows the presence subspace is sufficient to move outputs. It does not show that the caption left the subspace untouched. A dormant-pathway illusion is possible if the presence direction partly lies in a subspace the downstream readers ignore while another part reactivates a pathway the caption had silenced. Restoration is consistent with H2 if the caption's write lives partly inside the patched subspace and the patch simply overwrites it.
- **Discriminating test.** Patch only the caption-shift component (no-caption → captioned) and separately only the presence component. Under H1 (orthogonal), each patch affects only its own variable: the caption patch removes the caption effect, and the presence patch is a near no-op on the matched-image control. Under H2, patching the shared directions does both.
- **Must-have controls for E3:**
  - Rowspace/nullspace split relative to a downstream reader. For the final-token residual stream, a practical stand-in is the rowspace of the readout for "yes"/"no" (unembedding difference) or of later-layer attention/MLP input weights.
  - Full-vector patch at the same site, as the upper bound.
  - Random-subspace patches of matched dimension, as the null distribution.
  - Held-out images, objects and caption templates, with subspaces fit on a train split.
  - Logit-difference and KL metrics, not just accuracy flips.
  - Optionally, a random-init model "dead salmon" check for the decodability claims.

### Gaps
- No published 2024–2026 paper found that empirically re-runs Makelov's factual-recall illusion with held-out data to settle the dispute. The reply argues but does not report that experiment ([arXiv HTML](https://arxiv.org/html/2401.12631v1)).
- Makelov's Section 8 recommendations and the factual-recall numbers were beyond the fetched portion of the page and were not extracted.

---

## 2. DAS, Boundless DAS, causal abstraction, ReFT/LoReFT, rank-one editing, AxBench and steering vs probing directions

### Takeaway
DAS learns an orthogonal rotation and aligns a k-dimensional subspace with a high-level causal variable via interchange interventions. It is the natural supervised tool for asking whether "presence" and "caption claim" are separable causal variables. Multi-task DAS (MDAS, from RAVEL) explicitly optimizes subspaces that satisfy several causal criteria at once, which is the right formulation for a disentanglement test. MIB finds supervised DAS the best causal-variable localizer, and AxBench finds difference-in-means best for detection. However, steering and probing directions are not the same object, and linear-map restrictions are what make these analyses non-vacuous (Sutter et al.).

### Cited Findings
**Geiger, Wu, Potts, Icard, Goodman. "Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations" (DAS).** arXiv:2303.02536. CLeaR 2024 **[venue not verified]**. Source: [arXiv](https://arxiv.org/abs/2303.02536).

- **Method.** Gradient-descent search for alignments in "non-standard bases", so that neurons can play multiple roles. This removes the assumption that high-level variables map to "disjoint sets of neurons". — [arXiv](https://arxiv.org/abs/2303.02536)

**Wu, Geiger, Icard, Potts, Goodman. "Interpretability at Scale: Identifying Causal Mechanisms in Alpaca" (Boundless DAS).** arXiv:2305.08809. NeurIPS 2023. Source: [arXiv](https://arxiv.org/abs/2305.08809).

- **Method.** Learns the subspace size as well.
- **Findings.** Alpaca-7B implements a causal model with two boolean variables, robust to input and instruction changes.
- **Code.** pyvene. — [arXiv](https://arxiv.org/abs/2305.08809)

**Geiger et al. "Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability."** arXiv:2301.04709. JMLR 2025 **[venue not verified]**. Source: [arXiv](https://arxiv.org/abs/2301.04709).

- **Claim.** Unifies activation/path patching, causal mediation, concept erasure, SAEs, DAS and steering, and formalizes polysemanticity and the linear representation hypothesis. — [arXiv](https://arxiv.org/abs/2301.04709)

**Huang, Wu, Potts, Geva, Geiger. "RAVEL: Evaluating Interpretability Methods on Disentangling Language Model Representations."** arXiv:2402.17700. ACL 2024. Source: [arXiv](https://arxiv.org/abs/2402.17700).

- **Method.** Introduces Multi-task DAS (MDAS) to find "distributed representations satisfying multiple causal criteria".
- **Findings.** MDAS is state of the art on RAVEL with Llama2-7B. — [arXiv](https://arxiv.org/abs/2402.17700)

**Mueller, Geiger, Wiegreffe et al. "MIB: A Mechanistic Interpretability Benchmark."** arXiv:2504.13151. ICML 2025. Source: [arXiv](https://arxiv.org/abs/2504.13151).

- **Finding.** For causal variable localization, "supervised DAS method performs best, while SAE features are not better than neurons". — [arXiv](https://arxiv.org/abs/2504.13151)

**Wu, Arora, Wang, Geiger, Jurafsky, Manning, Potts. "ReFT: Representation Finetuning for Language Models."** arXiv:2404.03592. NeurIPS 2024 **[venue not verified; arXiv comment says "preprint"]**. Source: [arXiv](https://arxiv.org/abs/2404.03592).

- **Method.** LoReFT learns low-rank linear subspace interventions on hidden states of a frozen model.
- **Finding.** 15×–65× more parameter-efficient than LoRA. — [arXiv](https://arxiv.org/abs/2404.03592)

**Wu, Arora, Geiger, Wang, Huang, Jurafsky, Manning, Potts. "AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders."** arXiv:2501.17148. ICML 2025 **[venue not verified]**. Source: [arXiv](https://arxiv.org/abs/2501.17148).

- **Findings (Gemma-2-2B/9B):**
  - for steering, "prompting outperforms all existing methods";
  - for concept detection, "difference-in-means, perform the best";
  - SAEs are not competitive;
  - introduces ReFT-r1. — [arXiv](https://arxiv.org/abs/2501.17148)

**Bao et al. "Faithful Bi-Directional Model Steering via Distribution Matching and Distributed Interchange Interventions" (Concept DAS).** arXiv:2602.05234. ICLR 2026 (arXiv comment). Source: [arXiv](https://arxiv.org/abs/2602.05234).

- **Method.** Uses distributed interchange interventions with a distribution-matching objective for bi-directional steering.
- **Findings.** Does not always beat preference-optimization methods on AxBench. — [arXiv](https://arxiv.org/abs/2602.05234)

**Meng, Bau, Andonian, Belinkov. "Locating and Editing Factual Associations in GPT" (ROME).** arXiv:2202.05262. NeurIPS 2022. Source: [arXiv](https://arxiv.org/abs/2202.05262).

- **Method.** Rank-one edits to mid-layer MLP weights. Makelov et al. show these are approximately equivalent to 1-D subspace activation patches. — [arXiv 2311.17030 HTML](https://arxiv.org/html/2311.17030v2)

**Tigges, Hollinsworth, Geiger, Nanda. "Linear Representations of Sentiment in Large Language Models."** arXiv:2310.15154. Source: [arXiv](https://arxiv.org/abs/2310.15154).

- **Finding.** A single sentiment direction is causal: ablating it loses 76% of above-chance SST zero-shot accuracy, and 36% of that comes from comma positions alone ("summarization motif"). — [arXiv](https://arxiv.org/abs/2310.15154)
- **Relevance.** Information can be summarized at non-obvious token positions, so site choice matters.

### Inferences
- **DAS/MDAS as a direct E3 variant.** Train two DAS subspaces jointly:
  - S_p, whose interchange (image A → image B, same caption) swaps the answer;
  - S_c, whose interchange (caption A → caption B, same image) swaps the caption effect.

  Then report:
  - principal angles between S_p and S_c;
  - cross-interchange effects: does swapping S_p change the caption-driven behavior, and vice versa?

  Under H1, S_p ⟂ S_c with no cross-effects. Under H2, there are small principal angles or substantial cross-effects. The MDAS objective (RAVEL) is the published way to enforce "isolate one variable while not affecting the other". It is also how you would show that disentanglement fails (H2) rather than assume it.
- **Keep the alignment maps linear and low-rank.** Report subspace dimensionality curves. With flexible maps, near-perfect IIA is uninformative (Sutter et al.).
- **Probe directions vs causal directions.** AxBench and MIB suggest using difference-in-means (DiffMean) directions for both detection and intervention baselines, alongside logistic-probe weight vectors. The two often differ.

### Gaps
- Venues for DAS (CLeaR 2024), ReFT (NeurIPS 2024), AxBench (ICML 2025), LEACE (NeurIPS 2023) and Causal Abstraction (JMLR) were not confirmed against proceedings in this session. A targeted search did not confirm them ([search result](https://arxiv.org/pdf/2303.02536v4.pdf)).
- No DAS or MDAS study on VLM visual-vs-text variables was found in this session.

---

## 3. Concept erasure (INLP, RLACE, LEACE) and whether erased concepts remain decodable or causally used

### Takeaway
Linear erasure guarantees only that linear probes can't recover the concept. Probe-derived subspaces (INLP) can include non-concept features (Kumar et al.). Multiclass log-linear models can indirectly recover erased concepts (log-linear guardedness), and probing accuracy does not track causal use (amnesic probing). For E1 and E2, that means two things:
- A presence probe surviving caption-subspace removal does not prove H1.
- The presence subspace built by INLP may be contaminated by caption-correlated directions.

### Cited Findings
**Ravfogel, Elazar, Gonen, Twiton, Goldberg. "Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection" (INLP).** arXiv:2004.07667. ACL 2020. Source: [arXiv](https://arxiv.org/abs/2004.07667).

- **Method.** Repeatedly train linear classifiers and project onto their null-space until the property is hard to separate linearly. — [arXiv](https://arxiv.org/abs/2004.07667)

**Ravfogel, Twiton, Goldberg, Cotterell. "Linear Adversarial Concept Erasure" (R-LACE).** arXiv:2201.12091. ICML 2022. Source: [arXiv](https://arxiv.org/abs/2201.12091).

- **Method.** Frames erasure as a linear minimax game.
- **Findings.** Existing solutions are "generally not optimal". The paper gives a closed form for some objectives and recovers a low-dimensional subspace. — [arXiv](https://arxiv.org/abs/2201.12091)

**Belrose, Schneider-Joseph, Ravfogel, Cotterell, Raff, Biderman. "LEACE: Perfect linear concept erasure in closed form."** arXiv:2306.03819. NeurIPS 2023 **[venue not verified]**. Source: [arXiv](https://arxiv.org/abs/2306.03819).

- **Method.** "provably prevents all linear classifiers from detecting a concept while changing the embedding as little as possible". "Concept scrubbing" erases the concept at every layer.
- **Code.** EleutherAI/concept-erasure. — [arXiv](https://arxiv.org/abs/2306.03819)

**Elazar, Ravfogel, Jacovi, Goldberg. "Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals."** arXiv:2006.00995. TACL 2021. Source: [arXiv](https://arxiv.org/abs/2006.00995).

- **Method.** Remove the property with INLP and measure the behavioral change.
- **Finding.** "conventional probing performance is not correlated to task importance". — [arXiv](https://arxiv.org/abs/2006.00995)

**Kumar, Tan, Sharma. "Probing Classifiers are Unreliable for Concept Removal and Detection."** arXiv:2207.04153. NeurIPS 2022. Source: [arXiv](https://arxiv.org/abs/2207.04153).

- **Finding.** Even when concept features alone give 100% accuracy, "a probing classifier is likely to use non-concept features". Post-hoc and adversarial removal can fail to remove the concept or destroy task features. — [arXiv](https://arxiv.org/abs/2207.04153)

**Ravfogel, Goldberg, Cotterell. "Log-linear Guardedness and its Implications."** arXiv:2210.10012. ACL 2023. Source: [arXiv](https://arxiv.org/abs/2210.10012).

- **Finding.** In the binary case, downstream log-linear models can't recover the concept. A multiclass log-linear model "can be constructed that indirectly recovers the concept in some cases". — [arXiv](https://arxiv.org/abs/2210.10012)

**Jiang, Kachinthaya, Petryk, Gandelsman. "Interpreting and Editing Vision-Language Representations to Mitigate Hallucinations."** arXiv:2410.02762. ICLR 2025. Source: [arXiv](https://arxiv.org/abs/2410.02762).

- **Method.** A VLM-specific linear erasure: "linearly orthogonalizing image features with respect to hallucinated object features".
- **Findings.** Hallucinations drop by up to 25.7% on COCO2014. Logit-lens shows more confident probabilities for real than for hallucinated objects. — [arXiv](https://arxiv.org/abs/2410.02762)

### Inferences
- **E1 (project out top-k caption-shift subspace, re-test probe).** If presence accuracy is unchanged, that is consistent with H1. It is also consistent with H2 where the probe uses a direction that happens to lie outside the caption shift's top-k PCs while other presence directions were overwritten. Guards:
  - Sweep k and compare with random-k projections and with projections of top-k PCs of the no-caption activations. The latter controls for anisotropy: removing high-variance directions hurts any probe.
  - Report results for a probe trained without captions and tested with captions (transfer), not only for a retrained probe. Retraining can find any residual presence direction, which conflates "information survives" with "the same readout survives".
  - Also test a nonlinear (MLP) probe after projection. Linear guardedness doesn't block nonlinear recovery.
- **E2 (INLP presence subspace).** Prefer LEACE or R-LACE to INLP for a minimal, principled presence subspace. Iterate INLP only until probe accuracy hits chance, and report the number of directions.

  To check contamination à la Kumar et al., fit the presence subspace on no-caption data only. Then test whether it also predicts caption content on images where presence is held fixed. If it does, the subspace carries caption-correlated directions, and principal angles to the caption subspace are inflated artificially.
- **Amnesic test for causal use.** Erase the presence subspace in the captioned run. If the yes/no output barely changes, the model's answer under a caption is not reading the presence subspace, even when that subspace is intact. That is a mediator-level version of "decodable but not used".

### Gaps
- I found no paper that applies LEACE or INLP to separate textual-claim vs visual-evidence information inside a VLM. Jiang et al. is the closest, and it erases object features from image tokens.

---

## 4. Linear representation hypothesis, superposition, near-orthogonality, and probe vs causal direction mismatch

### Takeaway
"Orthogonal" is only meaningful under a stated inner product. Park, Choe and Veitch show Euclidean cosine can mislead, and propose a causal inner product under which causally separable concepts are orthogonal. Superposition means many features share near-orthogonal directions, so small but nonzero overlap is expected even for "independent" features. Probe accuracy and probe direction are weak evidence about which direction the model uses: difference-in-means directions are more causally implicated than logistic-probe directions.

### Cited Findings
**Park, Choe, Veitch. "The Linear Representation Hypothesis and the Geometry of Large Language Models."** arXiv:2311.03658. ICML 2024. Source: [arXiv](https://arxiv.org/abs/2311.03658).

- **Claim.** Formalizes linear representations in the output space (connected to probing) and the input space (connected to steering). It identifies a "particular (non-Euclidean) inner product that respects language structure" (the causal inner product), which unifies these notions. — [arXiv](https://arxiv.org/abs/2311.03658)

**Elhage et al. "Toy Models of Superposition."** arXiv:2209.10652 (Transformer Circuits, 2022). Source: [arXiv](https://arxiv.org/abs/2209.10652).

- **Claim.** Sparse features are stored in superposition, with a phase change and polytope geometry. — [arXiv](https://arxiv.org/abs/2209.10652)

**Belinkov. "Probing Classifiers: Promises, Shortcomings, and Advances."** arXiv:2102.12452. Computational Linguistics 2022. Source: [arXiv](https://arxiv.org/abs/2102.12452).

- **Content.** A critical review of probing limitations. — [arXiv](https://arxiv.org/abs/2102.12452)

**Ravichander, Belinkov, Hovy. "Probing the Probing Paradigm: Does Probing Accuracy Entail Task Relevance?"** arXiv:2005.00719. EACL 2021. Source: [arXiv](https://arxiv.org/abs/2005.00719).

- **Finding.** Models encode properties not needed for the task, "even when distributed in the data as random noise". — [arXiv](https://arxiv.org/abs/2005.00719)

**Marks, Tegmark. "The Geometry of Truth."** arXiv:2310.06824. COLM 2024. Source: [arXiv](https://arxiv.org/abs/2310.06824).

- **Finding.** Difference-in-means probes "generalize as well as other probing techniques while identifying directions which are more causally implicated in model outputs". — [arXiv](https://arxiv.org/abs/2310.06824)

**Bürger, Hamprecht, Nadler. "Truth is Universal: Robust Detection of Lies in LLMs."** arXiv:2407.12831. NeurIPS 2024. Source: [arXiv](https://arxiv.org/abs/2407.12831).

- **Finding.** Truth lives in a two-dimensional subspace, and a 1-D probe fails to generalize to negations. The lie detector reaches 94% accuracy. — [arXiv](https://arxiv.org/abs/2407.12831)
- **Relevance.** A concept can need >1 dimension, with one dimension interacting with context (polarity). This directly models "caption overwrites part of the presence subspace" (H2).

### Inferences
- **Principal angles in E2.** Compute them both in Euclidean coordinates and after whitening by the activation covariance (a practical proxy for a causal or estimated inner product). LLM residual streams are highly anisotropic, so Euclidean angles between top-variance subspaces can be misleadingly small.
- **Baseline for "orthogonal".** Compare against the angle distribution between random subspaces of matched dimension, and between presence subspaces fit on disjoint data halves (a reliability ceiling). In d ≈ 3–4k dimensions, random k-dim subspaces are already near-orthogonal for small k, so "orthogonal" must mean "no closer than random", and "overlap" must mean "significantly smaller angle than random".
- **Two-dimensional presence.** The Bürger et al. result suggests fitting a 2–3-D presence subspace, e.g. a general presence axis plus a caption-agreement axis. Then test whether the caption shift loads only on the context-sensitive axis. That would be a clean H2 signature: partial overwrite of a multi-dimensional subspace.

### Gaps
- I did not find a paper that applies the causal inner product to multimodal (image-token) representations.

---

## 5. Recent work measuring overlap between a context/prompt-induced shift and a stimulus/knowledge subspace (LLMs and VLMs)

### Takeaway
The closest LLM analogues point toward a separate, low-dimensional "which source to follow" control subspace. That is a context-vs-prior knob distinct from the content subspace: a 1-D knob (Minder et al.) and separate routing subspaces (Huang & Hahn). Knowledge-conflict signals are probe-detectable mid-network, and context overrides happen at a "critical layer" late in the network. Sycophancy work finds the "user is wrong" signal intact while deference is written along a different direction.

VLM work from 2025–2026 repeatedly reports an "encoding–grounding dissociation". Visual evidence stays linearly decodable when the text or prior wins, and failure sits in late arbitration and routing. One paper explicitly finds that a decodable signal can be orthogonal to (not routed onto) the behavior-controlling direction. On balance, the literature favors H1-like geometry for the information itself, plus a separate arbitration/routing mechanism. H2-type partial overwrite appears in deeper layers ("representational divergence", "critical layer").

### Cited Findings
**LLM: context vs prior knowledge**

**Minder, Du, Stoehr, Monea, Wendler, West, Cotterell. "Controllable Context Sensitivity and the Knob Behind It."** arXiv:2411.07404. ICLR 2025. Source: [arXiv](https://arxiv.org/abs/2411.07404).

- **Findings:**
  - Fine-tuned Llama-3.1, Mistral-v0.3 and Gemma-2 reach 85–95% on the follow-context vs follow-prior task.
  - A "1-D subspace in a single layer" encodes whether the model follows context or prior.
  - The same subspace works in base and instruct models of the family.
  - Performance correlates with separation in that subspace. — [arXiv](https://arxiv.org/abs/2411.07404)

**Huang, Hahn (NDM), arXiv:2508.01916.** At 2B scale they find "separate subspaces mediating context and parametric knowledge routing". — [arXiv](https://arxiv.org/abs/2508.01916)

**Zhao et al. "Analysing the Residual Stream of Language Models Under Knowledge Conflicts."** arXiv:2410.16090. NeurIPS 2024 Foundation Model Interventions workshop. Source: [arXiv](https://arxiv.org/abs/2410.16090).

- **Findings.** Conflict is "accurately detected by probing the intermediate model activations". The residual stream shows "significantly different patterns" depending on whether the model relies on context or parametric knowledge. — [arXiv](https://arxiv.org/abs/2410.16090)

**Zhao et al. "Steering Knowledge Selection Behaviours in LLMs via SAE-Based Representation Engineering" (SpARE).** arXiv:2410.15999. NAACL 2025. Source: [arXiv](https://arxiv.org/abs/2410.15999).

- **Findings.** Conflict signals appear at mid-layers. SAE-feature edits control which knowledge source is used: +10% over other representation-engineering methods and +15% over contrastive decoding. — [arXiv](https://arxiv.org/abs/2410.15999)

**Ortu, Jin, Doimo, Sachan, Cazzaniga, Schölkopf. "Competition of Mechanisms: Tracing How Language Models Handle Facts and Counterfactuals."** arXiv:2402.11655. ACL 2024. Source: [arXiv](https://arxiv.org/abs/2402.11655).

- **Finding.** Factual-recall and in-context counterfactual mechanisms compete. Specific attention positions control their relative strength. — [arXiv](https://arxiv.org/abs/2402.11655)

**Halawi, Denain, Steinhardt. "Overthinking the Truth: Understanding how Language Models Process False Demonstrations."** arXiv:2307.09476. ICLR 2024 **[venue not verified]**. Source: [arXiv](https://arxiv.org/abs/2307.09476).

- **Findings.**
  - Under correct vs incorrect demonstrations, early layers behave the same, then diverge sharply at a "critical layer".
  - Late "false induction heads" copy false context, and ablating them reduces overthinking. — [arXiv](https://arxiv.org/abs/2307.09476)

**LLM: sycophancy (user-claim vs knowledge)**

**Wang, Li, Yang, Zhang, Wang. "When Truth Is Overridden: Uncovering the Internal Origins of Sycophancy in Large Language Models."** arXiv:2508.02087 (2025). Source: [arXiv](https://arxiv.org/abs/2508.02087).

- **Finding.** Sycophancy emerges in two stages: "(1) a late-layer output preference shift and (2) deeper representational divergence", described as "a structural override of learned knowledge in deeper layers". — [arXiv](https://arxiv.org/abs/2508.02087)

**Pandey. "LLMs Know They're Wrong and Agree Anyway: The Shared Sycophancy-Lying Circuit."** arXiv:2604.19117 (2026, single author, unrefereed). Source: [arXiv](https://arxiv.org/abs/2604.19117).

- **Findings (12 open models):**
  - The same heads carry a "this statement is wrong" signal under user pressure.
  - Silencing them flips sycophancy while leaving factual accuracy intact.
  - Opinion-agreement "writes into an orthogonal direction". — [arXiv](https://arxiv.org/abs/2604.19117)
- **Unverified detail.** A search summary also reported cosines of 0.43–0.81 between lying and sycophancy directions and |cos| < 0.14 for opinion vs factual. **[from search snippet, not checked in full text]** — [arXiv](https://arxiv.org/abs/2604.19117)

**Vennemeyer, Duong, Zhan, Jiang. "Sycophancy Is Not One Thing: Causal Separation of Sycophantic Behaviors in LLMs."** arXiv:2509.21305. EMNLP 2026 (arXiv comment). Source: [arXiv](https://arxiv.org/abs/2509.21305).

- **Findings.** Sycophantic agreement, sycophantic praise and genuine agreement "are encoded along distinct linear directions" and are independently steerable. — [arXiv](https://arxiv.org/abs/2509.21305)

**Baez, Karny, Pataranutaporn. "Dissociating the Internal Representations of Sycophancy in LLMs."** arXiv:2607.07003. ICML 2026 Mech Interp Workshop. Source: [arXiv](https://arxiv.org/abs/2607.07003).

- **Finding.** Whether factual and opinion sycophancy share a representation is model-dependent ("either more aligned or more distinct"). — [arXiv](https://arxiv.org/abs/2607.07003)

**Ghandeharioun et al. "Who's asking? User personas and the mechanics of latent misalignment."** arXiv:2406.12094. Source: [arXiv](https://arxiv.org/abs/2406.12094).

- **Finding.** Harmful content "can persist in hidden representations and can be extracted by decoding from earlier layers" even when outputs are safe. Persona steering vectors' geometry predicts their effect. — [arXiv](https://arxiv.org/abs/2406.12094)

**VLMs: text/prior vs visual evidence**

**Nooralahzadeh, Rohanian, Zhang, Fürst, Stockinger. "Arbitration Failure, Not Perceptual Blindness: How Vision-Language Models Resolve Visual-Linguistic Conflicts."** arXiv:2604.09364 (2026). Source: [arXiv](https://arxiv.org/abs/2604.09364).

- **Findings (10 VLMs):**
  - Visual attributes are linearly decodable from early layers (AUC > 0.86), with "nearly identical" accuracy for successful and failed samples.
  - The final-layer logit gap predicts grounding (ρ = 0.847).
  - Last-token patching does not affect VLMs, but full-sequence patching at the identified layers alters 60–84% of outputs.
  - "image tokens carry almost all of the causal impact, while text tokens have none".
  - Steering improves grounding by up to +3.8%. — [arXiv](https://arxiv.org/abs/2604.09364)

**Vankadaru, DuTell. "Believing Is Seeing: How Vision-Language Models Decide to Believe an Image."** arXiv:2611.36891 (Nov 2026). Source: [arXiv](https://arxiv.org/abs/2611.36891).

- **Findings (11 models):**
  - The decision weighs image clarity and prior strength independently.
  - Object evidence moves from image tokens to the answer position "in the second half of the network" via a small set of heads, and the model uses this pathway whether or not there is a conflict.
  - Removing the heads hands decisions to the prior, but amplifying them recovers only 12–33% of overridden images. — [arXiv](https://arxiv.org/abs/2611.36891)

**Bendre. "Decodable but Not Routed: How Text-Derived Refusal Sees Harmful Images in Vision-Language Models."** arXiv:2612.32205 (Dec 2026, 9-page preprint). Source: [arXiv](https://arxiv.org/abs/2612.32205).

- **Findings:**
  - Qwen2.5-VL: image and text harm directions converge (cosine 0.95), and ablating the text direction removes image refusal (0.98 → 0.00).
  - LLaVA-1.5: they stay apart (cosine ≤ 0.45).
  - A linear probe hits AUROC ≥ 0.99 in both models, "as does a bag-of-words baseline with no model".
  - Against a "random-direction null", Qwen2.5-VL routes at most 28% of the text harm gap, only in layers 16–21. — [arXiv](https://arxiv.org/abs/2612.32205)

**Fu, Bonnen, Guillory, Darrell. "Hidden in plain sight: VLMs overlook their visual representations."** arXiv:2506.08008 (2025). Source: [arXiv](https://arxiv.org/abs/2506.08008).

- **Findings.** VLMs perform far worse than direct readouts of their vision encoders, near chance on some tasks. The bottleneck is the LM's use of "visual information easily accessible throughout the entire model". — [arXiv](https://arxiv.org/abs/2506.08008)

**Deng, Cao, Chen, Hooi. "Words or Vision: Do Vision-Language Models Have Blind Faith in Text?"** arXiv:2503.02199. CVPR 2025. Source: [arXiv](https://arxiv.org/abs/2503.02199).

- **Findings (10 VLMs).** "blind faith in text": the models trust text over images under inconsistency. Token order "can exacerbate it due to positional biases inherited from language models". — [arXiv](https://arxiv.org/abs/2503.02199)
- **Relevance.** This also bears on the Appendix O question about caption/question/image ordering.

**Neo, Ong, Torr, Geva, Krueger, Barez. "Towards Interpreting Visual Information Processing in Vision-Language Models."** arXiv:2410.07149. ICLR 2025. Source: [arXiv](https://arxiv.org/abs/2410.07149).

- **Findings.** In LLaVA, object identification drops over 70% when object-specific image tokens are ablated. Object information is extracted at the last token, as in factual recall. — [arXiv](https://arxiv.org/abs/2410.07149)

**Zhang, Yadav, Han, Shutova. "Cross-modal Information Flow in Multimodal Large Language Models."** arXiv:2411.18620. Source: [arXiv](https://arxiv.org/abs/2411.18620).

- **Findings (LLaVA).**
  - Lower layers move general image features into question tokens.
  - Middle layers move object-specific information.
  - Higher layers propagate to the last position. — [arXiv](https://arxiv.org/abs/2411.18620)

**Osaka et al. "What Keeps Vision-Language Models Looking at the Image?"** arXiv:2607.12815 (2026). Source: [arXiv](https://arxiv.org/abs/2607.12815).

- **Finding.** "Supplying the required attributes as text in the context weakens" direct image dependence. — [arXiv](https://arxiv.org/abs/2607.12815)
- **Title discrepancy.** The search engine listed the v2 HTML under the title "Visual Access Boundaries in Vision-Language Model Reasoning" ([html v2](https://arxiv.org/html/2607.12815v2)), but the arXiv API returns the title above for v3.

### Inferences
- **Converging picture.** (1) Visual evidence stays decodable under conflicting text (Nooralahzadeh; Vankadaru; Fu). (2) Control over which source wins lives in a low-dimensional, separable routing/arbitration subspace or head set (Minder; Huang & Hahn; Pandey; Vankadaru). (3) Text-induced override becomes a real representational change only late (Halawi's critical layer; Wang et al.'s "deeper representational divergence").

  This predicts layer dependence for our probe question. At early and mid layers, the caption shift should be near-orthogonal to presence (H1-like). At late layers near the answer position, the caption should partially overwrite the presence readout (H2-like). Report principal angles and E1 projection results as a function of layer, not at one layer.
- **Position matters in VLMs.** Nooralahzadeh et al. found last-token patching ineffective and full-sequence/image-token patching effective. E3 should therefore patch at (a) image-token positions, (b) caption-token positions and (c) the final position separately. A subspace patch at the last token alone may falsely suggest the presence component is causally inert.
- **Copy Bendre's controls:**
  - a random-direction null for "routing" fraction;
  - a no-model baseline (e.g., a bag-of-words or vision-encoder-only probe) for decodability.

  If a probe on vision-encoder outputs alone gets the same presence accuracy, "presence is decodable in the LM under captions" is trivially expected and says little about LM-internal disjointness.

### Gaps
- No paper found that computes principal angles between a caption-induced (text-claim) shift subspace and an image-evidence subspace inside a VLM's LM backbone. That would be a novel contribution.
- Several 2026 papers (Pandey; Vankadaru & DuTell; Bendre; Nooralahzadeh et al.; Osaka et al.) are unrefereed preprints. Their numbers come from abstracts only.
- A search snippet attributes further numbers to Pandey (cosines 0.43–0.81, |cos| < 0.14) that I did not verify against the paper body.
