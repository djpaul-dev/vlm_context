# How VLMs combine image evidence with conflicting text context: an annotated bibliography for the H1/H2 question

Our finding: a linear probe on hidden states at the object's question tokens still separates visible from absent objects even when every input carries the same false caption, "There is a X."
- **H1 (disjoint subspaces):** caption/text information and visual-presence information sit in orthogonal or disjoint subspaces, so the caption cannot touch the probe direction.
- **H2 (partial overwrite):** the caption overwrites only part of the visual-presence subspace (a shared or overlapping direction), and the rest survives and is still linearly readable.

**How citations were checked.** I checked every arXiv ID, title and author list against the arXiv export API (export.arxiv.org) on 2026-12-27. A venue is marked "(arXiv comment)" when it comes from the arXiv comment or journal-ref field, and "(venue from memory, unverified)" when I did not see it on a primary page. The numbers come from the arXiv abstracts, or from the arXiv HTML full text where the note says "full text".

---

## 1. Modality gap and modality-specific vs shared subspaces inside multimodal LLMs

### Takeaway
Inside LLaVA-style models, image-token and text-token representations occupy clearly separate regions ("cones"). They partly converge with depth (median cosine about 0.2 rising to about 0.5 in LLaVA), but they never merge, and natively multimodal models keep them nearly orthogonal. This geometry is measured **between token positions** (image tokens vs text tokens). None of this work tests whether **caption information and visual information inside the same text-token residual** are orthogonal, which is exactly our H1/H2 question.

### Cited Findings
- **Liang, Zhang, Kwon, Yeung, Zou. "Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning." NeurIPS 2022 (arXiv comment). arXiv:2203.02053.**
  - Method: geometric analysis of CLIP-style embedding spaces.
  - Findings: image and text embeddings sit "at arm's length" in the shared space. The gap comes from the narrow cone produced by initialization, and contrastive learning (through its temperature) keeps it there. Changing the gap distance affects zero-shot accuracy and fairness. — [arXiv](https://arxiv.org/abs/2203.02053)
  - Bearing: this gap lives in a dual-encoder output space, not in the LLM residual stream, so it is only a weak prior for H1.
- **Shukor & Cord. "Implicit Multimodal Alignment: On the Generalization of Frozen LLMs to Multimodal Inputs." NeurIPS 2024 (arXiv comment). arXiv:2405.16700.**
  - Method: representation analysis of frozen LLMs fed image, video, audio and text tokens.
  - Findings:
    - Perceptual tokens are "easily distinguishable from textual ones inside LLMs." No complete translation to text tokens exists, yet the two are "implicitly aligned" (IMA).
    - The implicit-alignment score correlates positively with task performance and **negatively with hallucination**, which the authors attribute to misalignment between internal perceptual and textual representations.
    - Perceptual tokens change only slightly across layers. — [arXiv](https://arxiv.org/abs/2405.16700)
  - Bearing: modality-separate cones are a structural precondition that makes H1 plausible at **image-token positions**. Our probe, however, reads **text (question) token positions**.
- **Serra, Ortu, Panizon, Valeriani, Basile, Ansuini et al. "The Narrow Gate: Localized Image-Text Communication in Native Multimodal Models." NeurIPS 2025 (arXiv comment). arXiv:2412.06646.**
  - Method: median cosine similarity and cluster homogeneity between image and text residuals, plus attention knockout and patching of the end-of-image token. Full text read.
  - Findings:
    - **Chameleon-7B/34B:** median image–text cosine stays below 0.10 at all layers ("nearly orthogonal"), and cluster homogeneity is 1.0 at every layer.
    - **Emu3:** cosine about 0.2, falling to about 0.
    - **LLaVA:** cosine about 0.2 rising to about 0.5 in late layers; homogeneity falls from about 1.0 to about 0.6.
    - **Native models (Chameleon):** blocking text→[EOI] collapses performance (MS-COCO 0.48→0.04), and patching [EOI] changes the predicted class in about 90% of cases.
    - **LLaVA:** blocking [EOI] does nothing (0.98→0.97), but blocking text→all image tokens collapses performance (0.98→0.01). Visual information reaches text through many image tokens ("distributed").
    - No formal linear-separability or orthogonal-subspace test is reported. — [arXiv](https://arxiv.org/abs/2412.06646), [full text](https://arxiv.org/html/2412.06646v4)
  - Bearing: in non-native VLMs (Qwen/Gemma/LLaVA-style), image and text representations **partially overlap** with depth. This weighs mildly against a strict H1 at late layers.
- **Nikankin, Arad, Gandelsman, Belinkov. "Same Task, Different Circuits: Disentangling Modality-Specific Mechanisms in VLMs." arXiv:2506.09047 (2025; venue not stated in the arXiv record).**
  - Findings:
    - Circuits for the same task posed on images vs on text are "largely disjoint between modalities" yet functionally similar. The differences lie mostly in processing the data positions.
    - Image-token representations "become aligned with the higher-performing analogous textual representations only towards later layers."
    - "Back-patching" late-layer visual-token representations into earlier layers closes about one third of the image–text accuracy gap on average. — [arXiv](https://arxiv.org/abs/2506.09047)
  - Bearing: modality-specific processing at the data positions fits a picture where visual-presence information is formed in its own subspace/circuit and becomes text-like only late. That supports H1 for early and middle layers.
- **Suharitdamrong, Alex, Zhu, Awais, Atito. "The Hidden Evolution of Disguised Visual Context inside the VLM." arXiv:2606.20077 (2026).**
  - Findings: visual tokens enter the LLM as "disguised visual context," raw representations without linguistic structure, and are reshaped in ways that depend on the integration paradigm (in-context vs layer-wise injection). A search-engine summary (not verified in the full text) said that the two layer-wise paradigms keep image and text tokens apart at every depth. — [arXiv](https://arxiv.org/abs/2606.20077)
- **Yu, Xin, Zhang et al. "Modality Gap-Driven Subspace Alignment Training Paradigm for MLLMs" (ReAlign/ReVision). arXiv:2602.07026 (2026).**
  - Findings: the modality gap decomposes into "stable biases and anisotropic residuals" within a fixed frame. A training-free alignment maps text representations into the image distribution. — [arXiv](https://arxiv.org/abs/2602.07026)
  - Bearing: the gap is better described as an offset plus anisotropic structure than as a simple orthogonality. This is useful for designing our subspace measurements: mean-centre before computing angles.

### Inferences
- The literature supports **modality-specific regions at image-token positions**. Once information has been copied into text positions, though, the residual is a mixture, and its overlap with text features grows with depth (LLaVA cosine about 0.5 late).
- So a strict H1 ("caption info and visual-presence info are orthogonal everywhere") is less likely in late layers than in middle layers. The natural prediction is that **H1-like separation is strongest in early and middle layers and erodes toward the output**, the same layers where DeCo/VISTA/MAC (section 3) see visual evidence lose the readout competition.
- Because our probe reads **question-token** positions, the relevant geometry is "visual content imported into text positions" vs "caption content imported into text positions." No paper above measures that directly.

### Gaps
- I found no paper that measures the principal angles between a caption-induced shift and a visual-presence probe direction at the same text-token position. This looks like an open contribution for us.
- Gemma-3 and Qwen2.5/3-VL modality-gap numbers inside the LLM were not found for these exact models; Narrow Gate covers LLaVA, Pixtral, Janus, Chameleon, Emu3 and VILA-U.

---

## 2. Text dominance, language-prior bias and "blind faith in text"

### Takeaway
When text and image conflict, most open VLMs follow the text. Misleading text cuts VQA accuracy roughly in half for 7B models, and the preference depends strongly on **token order**: text placed before the image increases text bias, and in combined conflicts the preference can flip sign with order. A single latent "modality-preference" direction can steer this behaviour. That steering is asymmetric, and it acts on arbitration more than on what is encoded.

### Cited Findings
- **Deng, Cao, Chen, Hooi. "Words or Vision: Do Vision-Language Models Have Blind Faith in Text?" CVPR 2025 (arXiv comment). arXiv:2503.02199.** Full text read.
  - Setup: 10 VLMs (GPT-4o/4o-mini, Claude Sonnet/Haiku, LLaVA-NeXT 7/13/34B, Phi-3.5, Molmo-7B-D, Qwen2-VL-7B) on VQAv2, DocVQA, MathVista and Brand Detection, each with matched, corrupted or irrelevant text.
  - Accuracy under corrupted text:
    - Qwen2-VL-7B: VQAv2 85.51→50.79, DocVQA 90.50→57.50, MathVista 55.40→28.90.
    - LLaVA-NeXT-7B: VQAv2 79.45→28.69, with a text-preference ratio (TPR) of 85.52%.
    - Claude Sonnet is robust: VQAv2 TPR 9.58%.
  - Instructions barely help: Qwen2-VL-7B TPR moves only from 16.8% ("focus on text") to 14.2% ("focus on image").
  - **Placing text before image tokens consistently increases text bias** (Phi-3.5; shown only in a figure).
  - Models favour text when text certainty is high and image certainty is low.
  - SFT on 1k samples with text augmentation raises LLaVA-NeXT-7B corrupted-text VQAv2 accuracy from 28.69 to 71.25.
  - **No internal-representation analysis** (behavioural results plus a theoretical bound tied to the imbalance of text-only vs multimodal training data). — [arXiv](https://arxiv.org/abs/2503.02199), [full text](https://arxiv.org/html/2503.02199v1)
  - Bearing: this is the behavioural premise of our study. The order effect bears directly on our Appendix O (caption/question/image ordering).
- **Zhang, Ma, Hou, Bai, Chen, Xiang et al. "Evaluating and Steering Modality Preferences in Multimodal Large Language Model" (MC²). arXiv:2505.20977 (2025; the HTML lists ICML among its keywords, venue unconfirmed).** Full text read.
  - Benchmark: 2,000 samples where the image and the text each support a different answer. Each modality alone gives above 95% accuracy.
  - Preference: most of the 20 MLLMs prefer text (LLaVA-1.5-7B Vision Ratio 13.4%). Qwen2.5-VL and InternVL3 lean visual, and visual preference grows with size within families. Vision Ratio correlates with the average of 7 visual benchmarks (Spearman ρ = 0.964).
  - Probing and steering:
    - A **preference direction** is the mean difference of last-token hidden states under "prefer vision" vs "prefer text" instructions. Layers 20–23 of Qwen2.5-VL-7B have the largest magnitude and lowest variance.
    - The direction is added, norm-matched, at every decoding step. On the MC² score, steering raises Qwen2.5-VL-7B 35.4→63.6 (text direction) and Qwen2-VL-7B 15.3→48.1 (vision direction).
    - Steering toward text raises attention to text tokens. — [arXiv](https://arxiv.org/abs/2505.20977), [full text](https://arxiv.org/html/2505.20977v3)
  - Bearing: a one-dimensional "which modality wins" axis exists at the **last token** in late layers. It controls arbitration, not perception, which fits our probe succeeding while the output follows the caption.
- **Lee, Yoon, Kim. "Same Semantics, Different Outcome: On the Modality Robustness of MLLMs under Knowledge Conflict." Findings of EMNLP 2026 (arXiv comment). arXiv:2609.00550.** Full text read.
  - Note: the "image" here is a rendered image of a text passage, not a natural scene.
  - 13 MLLMs follow counter-parametric context **more readily in image form than in text form** (9/13 models positive on each dataset; LLaVA models are the exception).
  - When conflicting text and image appear together, **input order decides the winner**: Qwen2.5-VL-7B's gap goes from −68.98 (image first) to +73.82 (text first), and InternVL3-8B's from −93.03 to +58.77. Up to about 67% of instances flip preference with order.
  - Steering is asymmetric: suppressing image dominance pushes toward text dominance in both orders. Prompting, steering and DPO are mostly ineffective; SFT helps moderately. — [arXiv](https://arxiv.org/abs/2609.00550), [full text](https://arxiv.org/html/2609.00550v1)
  - Bearing: strong prior evidence that **ordering changes the route** (Appendix O). The asymmetry suggests one shared arbitration axis, not two independent channels.
- **Pan, Lu, Wong, Chai, Wang. "Beyond Modality Preference: Controlling Multimodal Arbitration under Modality Conflict in MLLMs." WACV 2027 (arXiv comment). arXiv:2611.12883.**
  - Finds a small set of **"arbitration heads"** that causally decide whether predictions follow visual or textual evidence. Biasing those heads gives training-free, bidirectional control, and the heads are stable across calibration-set sizes. — [arXiv](https://arxiv.org/abs/2611.12883)
- **Li, Ji, Fan, Lu, Yang, Yang et al. "Have the VLMs Lost Confidence? A Study of Sycophancy in VLMs" (MM-SY). arXiv:2410.11302 (2024).**
  - Probing shows that "the ability to prevent sycophancy is predominantly observed in higher layers." Lack of attention to image knowledge in high layers may cause sycophancy, and boosting high-layer image attention mitigates it. — [arXiv](https://arxiv.org/abs/2410.11302)
- **Qraitem, Tasnim, Teterwak, Saenko, Plummer. "Vision-LLMs Can Fool Themselves with Self-Generated Typographic Attacks." arXiv:2402.00626 (2024).**
  - Misleading text rendered **inside the image** reduces classification accuracy by up to 60% (InstructBLIP, MiniGPT4, GPT-4V). — [arXiv](https://arxiv.org/abs/2402.00626)
  - Bearing: text-in-image is a useful control for us. If the caption is delivered as pixels, does the probe still separate?
- **Vo, Nguyen, Taesiri, Dang, Nguyen, Kim. "Vision Language Models are Biased." arXiv:2505.23941 (2025).**
  - State-of-the-art VLMs average **17.05%** counting accuracy on counterfactual versions of familiar subjects (e.g., a 4-stripe Adidas-like logo). Removing backgrounds adds 21.09 points. — [arXiv](https://arxiv.org/abs/2505.23941)
- **Liu, Wang, Yuan, Huang, Liu, He et al. "Insight Over Sight: Exploring the Vision-Knowledge Conflicts in Multimodal LLMs." ACL 2025 main (arXiv comment). arXiv:2410.08145.**
  - 374 images and 1,122 QA pairs. MLLMs over-rely on parametric knowledge for about 20% of queries, especially Yes/No questions. — [arXiv](https://arxiv.org/abs/2410.08145)
- **Golovanevsky, Rudman, Lepori, Bar, Singh, Eickhoff. "Pixels Versus Priors: Controlling Knowledge Priors in VLMs through Visual Counterfacts" (Visual CounterFact, PvP). arXiv:2505.17127 (2025; venue not stated).** Full text read.
  - Models: LLaVA-Next-7B, Qwen2-VL-7B, Janus-Pro-7B.
  - Logit lens: **the prior answer dominates early layers, and the visual (counterfactual) answer takes over in mid-to-late layers**. This is a competition, with the visual answer winning at the output for a "this" prompt.
  - PvP steering vectors are differences of means of last-token hidden states between "this" and "most" prompts on the same counterfactual image, injected over layer windows (e.g., color layers 14–16 for LLaVA, 17–19 for Qwen). They shift 99.3% of color and 80.8% of size predictions. WK→CF steering raises image attention by up to 40%.
  - **No orthogonality analysis** of the prior and visual directions. — [arXiv](https://arxiv.org/abs/2505.17127), [full text](https://arxiv.org/html/2505.17127v2)
- **Zhu, Liu, Wang, Tu, Chen. "Unraveling Cross-Modality Knowledge Conflicts in LVLMs." arXiv:2410.03659 (2024).**
  - Conflict rates between visual and textual answers stay high regardless of model size. A contrastive metric identifies conflicting samples, and dynamic contrastive decoding gives +2.24% accuracy (LLaVA-34B). — [arXiv](https://arxiv.org/abs/2410.03659)
- **Leng, Zhang, Chen, Li, Lu, Miao et al. "Mitigating Object Hallucinations in LVLMs through Visual Contrastive Decoding" (VCD). arXiv:2311.16922 (CVPR 2024; venue from memory, unverified).**
  - Contrasting the output distributions for the original and a distorted image reduces "over-reliance on statistical bias and unimodal priors." — [arXiv](https://arxiv.org/abs/2311.16922)

### Inferences
- Behaviourally, text wins in most open 7B VLMs (TPR often above 50%; Deng). Order is a first-order factor (Deng; Lee et al.), so **Appendix O should expect order to change both the behavioural caption-following rate and possibly the layer at which arbitration happens**.
- Mechanistic work (MC², PvP, arbitration heads) locates the switch at **last-token, mid-to-late layers or specific heads**, downstream of where visual content is encoded. This fits "the caption mostly acts on the readout/arbitration," which is compatible with both H1 and H2 at question tokens but argues that the caption's main effect is **not** to erase visual content upstream.

### Gaps
- None of these papers probes **question-token** states under a false caption. The closest is Deng, which has no internals.
- I could not verify per-order numbers for Deng's token-order analysis (figure only).

---

## 3. Hidden knowledge: models encode more than they say (VLMs and LLMs)

### Takeaway
Strong and recent convergent evidence shows that VLMs **encode the correct visual fact linearly in intermediate layers even when the output is wrong**: probe AUC above 0.86 at about 10% depth and above 0.99 at mid-depth, with encoding strength identical for successes and failures. What predicts failure is the final-layer logit gap (arbitration), not encoding strength. This is the closest prior art to our result. What is new in ours is the controlled false caption and the question-token readout position.

### Cited Findings
- **Nooralahzadeh, Rohanian, Zhang, Fürst, Stockinger. "Arbitration Failure, Not Perceptual Blindness: How Vision-Language Models Resolve Visual-Linguistic Conflicts." arXiv:2604.09364 (2026; venue not stated).** Full text read. **The most relevant single paper.**
  - Setup: ten VLMs (LLaVA-1.5/Next/OneVision, Qwen2-VL incl. 72B, InternVL2 incl. 26B, BLIP-2, Janus-Pro), counterfactual attributes (e.g., blue banana).
  - Encoding:
    - Logistic-regression probes decode the visual attribute with AUC above 0.86 at about 10% depth and above 0.99 by mid-depth.
    - Mean probe confidence is **the same for success and failure samples** (e.g., Qwen2-VL .905 vs .909).
    - Encoding strength predicts individual outcomes only at AUC 0.528. The final-layer logit gap predicts grounding (ρ = 0.847), and encoding strength does not (ρ = 0.198).
  - "Multimodal Arbitration Crossover" layers sit at 36–71% depth.
  - Activation patching:
    - **Last-token patching does nothing** (0–1% flips).
    - **Full-sequence patching at the MAC layer flips 60–84%** of outputs, with zero reverse flips across 900 samples.
    - **Image-token-only patching retains 70–101% of the effect, and text-token-only patching gives 0–2%.**
  - Early-layer linear or SAE steering improves grounding by +1.4 to +3.8 points.
  - The paper does **not** test orthogonality of the prior and visual signals. — [arXiv](https://arxiv.org/abs/2604.09364), [full text](https://arxiv.org/html/2604.09364v2)
  - Bearing: "encoding unchanged, readout loses" is what H1 predicts at the encoding site. The conflict in this paper, however, comes from a **parametric prior**, not an in-context caption. Its probe token positions are not specified.
- **Nguyen Quang, Gao, Pu, Zhang, Sun, Liu. "Senses Wide Shut: A Representation-Action Gap in Omnimodal LLMs" (IMAVB). arXiv:2605.13737 (2026).**
  - When a **textual premise contradicts video or audio**, hidden states "reliably encode premise-perception mismatches even when the same models almost never reject the false claim." (A search summary gave up to 86% probe recovery; not verified in the full text.)
  - The gap is modality-asymmetric (audio worse) and resists 7 prompt variants. Probe-guided logit adjustment improves rejection. — [arXiv](https://arxiv.org/abs/2605.13737)
  - Bearing: the closest analogue to our **false-text-premise** setting, and it gives the same qualitative result. It probes for a **mismatch** signal, whereas we probe for **presence**. A mismatch detector needs both caption and visual information to be readable, which is evidence against total overwrite.
- **Kogilathota, Vallabha E G, Sun, Zhou. "HALP: Detecting Hallucinations in VLMs without Generating a Single Token." arXiv:2603.05465 (2026).**
  - Probes on pre-generation states reach up to 0.93 AUROC (Gemma-3-12B, Phi-4-VL, Molmo-7B). **Late query-token states are the most predictive for most models**, while Qwen2.5-VL-7B relies more on visual-only features (about 0.79 AUROC). — [arXiv](https://arxiv.org/abs/2603.05465)
  - Bearing: supports reading the probe at **query/question tokens**, and warns that the best site differs by architecture (Qwen vs Gemma).
- **Zhang, Yadav, Han, Shutova. "Cross-modal Information Flow in Multimodal Large Language Models." CVPR 2025 (arXiv journal-ref). arXiv:2411.18620.** Full text read.
  - Method: attention knockout on LLaVA-1.5-7B/13B, LLaVA-v1.6 and Llama3-LLaVA-NeXT.
  - Image→question flow happens in two stages:
    - Whole-image features flow into **question tokens** in layers about 0–4 (blocking costs about 60% answer probability).
    - **Object-specific** patches flow into the question tokens around layer 10 (blocking costs about 21%).
  - Question→last position flow in middle layers then carries the answer (up to about 30% drop). Direct image→last flow is negligible. — [arXiv](https://arxiv.org/abs/2411.18620), [full text](https://arxiv.org/html/2411.18620v2)
  - Bearing: gives a **mechanistic reason why the object's question tokens hold visual-presence information**. Those tokens attend to the object's patches in middle layers. Whether the caption tokens (which precede them) contaminate that write is exactly H1 vs H2.
- **Wang, Chen, Zhang, Tian, Xu, Deng et al. "MLLM can see? Dynamic Correction Decoding for Hallucination Mitigation" (DeCo). ICLR 2025 (arXiv comment). arXiv:2410.11779.**
  - MLLMs "are actually able to recognize visual objects in the preceding layers" even when they hallucinate. The authors attribute this to language priors suppressing visual information in final layers, and fix it by mixing preceding-layer logits into the final layer. — [arXiv](https://arxiv.org/abs/2410.11779)
- **Li, Shi, Gao, Liu, Wang, Chen et al. "The Hidden Life of Tokens: Reducing Hallucination of LVLMs via Visual Information Steering" (VISTA). arXiv:2502.03628 (2025).**
  - Three patterns: "gradual visual information loss," "early excitation" (meaningful tokens peak before the final layer) and "hidden genuine information" (grounded tokens keep high rank without being decoded). Steering cuts hallucination by about 40%. — [arXiv](https://arxiv.org/abs/2502.03628)
- **Fu, Bonnen, Guillory, Darrell. "Hidden in plain sight: VLMs overlook their visual representations." arXiv:2506.08008 (2025).**
  - VLMs fall to near chance on vision-centric tasks that a direct readout of their own visual encoder solves. The bottleneck is the LLM's use of "visual information easily accessible throughout the entire model." — [arXiv](https://arxiv.org/abs/2506.08008)
- **Duan, Kong, Cheng et al. "TruthPrInt: Mitigating LVLM Object Hallucination via Latent Truthful-Guided Pre-Intervention." ICCV 2025 (arXiv comment). arXiv:2503.10602.**
  - LVLM internal states are "high-specificity per-token indicators" of hallucination. Different LVLMs share "generic truthful directions" in common latent subspaces (ComnHallu aligns them across models). — [arXiv](https://arxiv.org/abs/2503.10602)
- **Li, Zhou, Zhao, Fang, Wen. "Analyzing and Mitigating Object Hallucination: A Training Bias Perspective" (POPEv2, Obliviate). arXiv:2508.04567 (2025).**
  - Counterfactual images (training images with objects masked) make LVLMs answer "Yes" to masked objects. Linear probes on the vision encoder, projector and each LLM layer locate the bias **primarily in the LM head**. Updating only the LM head (about 2% of parameters) reduces hallucination. — [arXiv](https://arxiv.org/abs/2508.04567)
  - Bearing: object-presence information survives in hidden states and the failure is at the readout. This is the same pattern as ours, for a different source of bias.
- **Jiang, Kachinthaya, Petryk, Gandelsman. "Interpreting and Editing Vision-Language Representations to Mitigate Hallucinations." ICLR 2025 (arXiv comment). arXiv:2410.02762.**
  - Logit-lens projections of image representations are more confident for real than for hallucinated objects. "ProjectAway" removes hallucinations by **linearly orthogonalizing image features with respect to hallucinated object features**, reducing hallucination by up to 25.7% on COCO2014 while preserving performance. — [arXiv](https://arxiv.org/abs/2410.02762)
- **Neo, Ong, Torr, Geva, Krueger, Barez. "Towards Interpreting Visual Information Processing in Vision-Language Models." ICLR 2025 (arXiv comment). arXiv:2410.07149.**
  - In LLaVA, ablating object-specific image tokens drops object identification by more than 70%. Visual tokens become increasingly interpretable in vocabulary space across layers, and object information is extracted at the last token, as in factual recall. — [arXiv](https://arxiv.org/abs/2410.07149)
- **Zhang, Khayatkhoei, Chhikara, Ilievski. "MLLMs Know Where to Look." ICLR 2025 (arXiv comment). arXiv:2502.17422.**
  - Attention lands on the right region even when the answer is wrong. — [arXiv](https://arxiv.org/abs/2502.17422)
- **Ben-Levi, Goldfeder, Zhao, Lapid, LeVi, Roush et al. "Mirage Probes: How Vision Models Fake Visual Understanding." arXiv:2606.13870 (2026).** A search result linked an ICML 2026 listing, which I did not verify.
  - "Mirage" answers (correct without an image) are linearly decodable at residual, MLP, attention and head sites, and a Naive Bayes text baseline cannot recover them.
  - There are two regimes: **textual biases** (answering from language priors without engaging visual representations) and **spurious images** (false visual content constructed in latent space). — [arXiv](https://arxiv.org/abs/2606.13870)
  - Bearing: a caption could either (a) bypass visual representations (H1-like: the caption rides its own channel) or (b) induce a spurious visual representation (H2-like: the caption writes into the visual subspace). Their probing framework is a template for telling these apart.
- **Ashok, Chaubey, Arai, May, Thomason. "Can VLMs Recall Factual Associations From Visual References?" Findings of EMNLP 2025 (arXiv comment). arXiv:2508.18297.**
  - Probes flag unreliable VLM responses with over 92% accuracy. — [arXiv](https://arxiv.org/abs/2508.18297)
- **Yao, Kulshrestha, Rauschmayr, Roberts, Zhu, Tsvetkov et al. "Reading Between the Lines: Abstaining from VLM-Generated OCR Errors via Latent Representation Probes." arXiv:2511.19806 (2025).**
  - Probes improve abstention by 7.6%, and **intermediate layers beat final layers**. — [arXiv](https://arxiv.org/abs/2511.19806)
- **Zohrabi, Hasani, Gupta, Soleymani Baghshah, Rohrbach, Rohrbach. "HaloProbe." ICML 2026 (arXiv comment). arXiv:2604.06165.**
  - Attention-based hallucination signals are confounded by token position and object repetition, which produces Simpson's paradox. — [arXiv](https://arxiv.org/abs/2604.06165)
  - Bearing: a caution for our probes. Control for token position and repetition of the object word (the caption repeats X).
- **Wang & Lai. "CLOSE." arXiv:2611.28589 (2026).**
  - Hidden-state hallucination signals; the model's own yes-probability gives 0.90–0.95 AUROC for its hallucinations. A search summary (not verified in the full text) said the signals peak at about 0.4–0.6 relative depth. — [arXiv](https://arxiv.org/abs/2611.28589)
- **LLM foundations:**
  - **Azaria & Mitchell. "The Internal State of an LLM Knows When It's Lying." arXiv:2304.13734 (Findings of EMNLP 2023; venue from memory, unverified).** Probe accuracy is 71–83%. — [arXiv](https://arxiv.org/abs/2304.13734)
  - **Burns, Ye, Klein, Steinhardt. "Discovering Latent Knowledge in Language Models Without Supervision" (CCS). ICLR 2023 (arXiv comment). arXiv:2212.03827.** CCS beats zero-shot accuracy by 4% and keeps high accuracy "even when models are prompted to generate incorrect answers." — [arXiv](https://arxiv.org/abs/2212.03827)
  - **Orgad, Toker, Gekhman, Reichart, Szpektor, Kotek et al. "LLMs Know More Than They Show." arXiv:2410.02707 (ICLR 2025; venue from memory, unverified).** Truthfulness information concentrates in specific (exact-answer) tokens, probes do not generalize across datasets, and models may encode the right answer while generating a wrong one. — [arXiv](https://arxiv.org/abs/2410.02707)

### Inferences
- Our finding replicates a now well-documented pattern ("encoding intact, arbitration fails") in a cleaner **in-context false-caption** design.
- The Nooralahzadeh patching result (image tokens carry the causal effect; text tokens do not; last-token patching is inert) suggests that the visual-presence variable is computed in image→question routes that the caption does not drive. That is mild evidence for H1 at the encoding stage.
- Orgad (token-specific encoding) and HALP (query tokens most predictive) justify reading the object's question tokens. Orgad's non-generalization warns that probe directions may be dataset-specific, so test whether the presence direction **transfers across caption conditions**.

### Gaps
- No paper reports whether a presence probe trained **without** a caption transfers unchanged to inputs **with** a false caption (same weights, same threshold). That transfer test is the most direct H1-vs-H2 discriminator, and I found nothing published.
- The probe token positions in 2604.09364 are not specified.

---

## 4. Context-vs-memory knowledge conflict mechanisms (LLMs and MLLMs)

### Takeaway
In LLMs, context-vs-memory conflicts are resolved by **opposing attention heads** (memory heads vs context heads) in later layers, and the conflict is **registered at mid-layers** in features that SAEs can isolate and edit. This "two streams, integrated late" picture is the LLM analogue of H1 (separate carriers, late competition). In VLMs, the analogous carriers are image-sourced vs caption-sourced information.

### Cited Findings
- **Jin, Cao, Yuan, Chen, Xu, Li et al. "Cutting Off the Head Ends the Conflict: A Mechanism for Interpreting and Mitigating Knowledge Conflicts in Language Models." arXiv:2402.18154 (Findings of ACL 2024; venue from memory, unverified).**
  - Memory heads and context heads with opposite effects appear in later layers. "The pivotal point at which knowledge conflicts emerge" is where the two inconsistent flows are integrated.
  - PH3 prunes heads to shift use of internal memory up 44.0% or of external context up 38.5% across 8 LMs. — [arXiv](https://arxiv.org/abs/2402.18154)
- **Zhao, Devoto, Hong, Du, Gema, Wang et al. "Steering Knowledge Selection Behaviours in LLMs via SAE-Based Representation Engineering" (SpARE). NAACL 2025 (arXiv comment). arXiv:2410.15999.**
  - LLMs "internally register the signals of knowledge conflict at mid-layers," so conflict is detectable from activations.
  - SAE features that control knowledge selection are edited at inference, beating other representation-engineering methods by 10% and contrastive decoding by 15%. — [arXiv](https://arxiv.org/abs/2410.15999)
- **Pan et al. 2611.12883** (section 2) is the multimodal counterpart of memory/context heads: "arbitration heads." — [arXiv](https://arxiv.org/abs/2611.12883)
- **Zhu et al. 2410.03659** (section 2): cross-modality parametric conflict and a contrastive detection metric. — [arXiv](https://arxiv.org/abs/2410.03659)

### Inferences
- If VLMs mirror LLMs, the caption-following decision is made by a few heads that move caption information (context heads) vs image information (visual heads) into the answer position. The visual-presence variable at question tokens could then stay intact (H1) while the heads decide which one gets copied forward.
- SpARE's point that conflict is registered mid-layer suggests a measurable **conflict feature** that is a function of both caption and visual information. Its presence in our setting would mean the two are jointly represented: some mixing, though not necessarily overwrite.

### Gaps
- No VLM paper applies SpARE-style SAE analysis to caption-vs-image conflict at question tokens. Gemma-3 has public SAEs (Gemma Scope 2), which would make this feasible, but I did not verify their coverage for the Gemma-3 VLM.

---

## 5. Steering/representation engineering for visual grounding vs text prior, and whether the directions are orthogonal

### Takeaway
Several works build **separate** "visual" and "textual" or "prior" directions and intervene with them, or **project out a prior subspace** (Nullu, ProjectAway) without destroying grounded performance. That shows language-prior / hallucination information is at least partly **linearly separable** from grounded visual content, which is consistent with H1. However, I found **no paper that reports the angle** between a text-prior direction and a visual-grounding direction. Steering results are asymmetric (PvP, Lee et al.), which hints at a shared arbitration axis (H2-like at the readout).

### Cited Findings
- **Liu, Ye, Xing, Zou. "Reducing Hallucinations in Vision-Language Models via Latent Space Steering" (VTI). arXiv:2410.15778 (ICLR 2025; venue from memory, unverified).**
  - Hallucination is attributed to "the sensitivity of text decoders to vision inputs." VTI steers latent representations to "enhance the stability of vision features." — [arXiv](https://arxiv.org/abs/2410.15778)
  - From memory, not re-verified: the visual direction comes from image-token features of clean vs perturbed images, the textual direction from hallucinated vs non-hallucinated captions, and the two are applied separately.
- **Chen, Zhang, Huang, Niu, Zhang, Wen et al. "ICT: Image-Object Cross-Level Trusted Intervention for Mitigating Object Hallucination in LVLMs." arXiv:2411.15268 (CVPR 2025; venue from memory, unverified).**
  - Intervention directions are applied to attention heads that encode overall-image and fine-grained object information, "mitigating the phenomenon of overly language priors." — [arXiv](https://arxiv.org/abs/2411.15268)
- **Yang, Zheng, Chen, Zhao, Lin, Shen. "Nullu: Mitigating Object Hallucinations in LVLMs via HalluSpace Projection." CVPR 2025 (arXiv comment). arXiv:2412.13817.**
  - A "HalluSpace" is found from hallucinated vs truthful caption embeddings, and the weights are orthogonalized so that features project into its null space.
  - "HalluSpaces generally contain prior information in the LLMs." Projecting them out mitigates hallucination "across different LVLM families" while keeping general-benchmark performance. — [arXiv](https://arxiv.org/abs/2412.13817)
  - Bearing: the language-prior subspace can be removed without destroying visual competence. **Strong indirect support for H1** (low-rank prior subspace roughly orthogonal to what grounded answers need), at least at the layers Nullu edits.
- **Jiang et al. ProjectAway (2410.02762)**, section 3: orthogonalizing image features against a hallucinated object's text direction removes that object while keeping real ones. — [arXiv](https://arxiv.org/abs/2410.02762)
- **Gan, Fu, Asilis, Liu, Yogatama, Sharan et al. "Textual Steering Vectors Can Improve Visual Understanding in MLLMs." arXiv:2505.14071 (2025).**
  - Steering vectors derived from the **text-only backbone** (SAE, mean shift, linear probing) improve multimodal accuracy, e.g., +7.3% spatial relations and +3.3% counting on CV-Bench. — [arXiv](https://arxiv.org/abs/2505.14071)
  - Bearing: text-derived directions act on visual content, so text and visual concepts share directions in the LLM residual. That weighs against a strict H1 for **concept** directions, though not necessarily for **presence-evidence** directions.
- **MC² preference direction** (section 2): a single last-token direction steers modality preference both ways. **PvP vectors** shift prior→visual answers with 99.3% (color) success, with an asymmetry (WK→CF more effective). **Lee et al.** report directional steering trade-offs by input order. — [arXiv 2505.20977](https://arxiv.org/abs/2505.20977), [arXiv 2505.17127](https://arxiv.org/abs/2505.17127), [arXiv 2609.00550](https://arxiv.org/abs/2609.00550)
- **Subspace-intervention methodology (needed to test H1 vs H2 causally):**
  - **Makelov, Lange, Nanda. "Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching." ICLR 2024 ([ICLR virtual page](https://iclr.cc/virtual/2024/poster/19100)); arXiv:2311.17030.** A subspace patch can change outputs "by activating a dormant parallel pathway leveraging another subspace that is causally disconnected from model outputs." This is shown on IOI and factual recall and linked to rank-1 fact editing. — [arXiv](https://arxiv.org/abs/2311.17030)
  - **Wu, Geiger, Huang, Arora, Icard, Potts et al. "A Reply to Makelov et al. (2023)'s 'Interpretability Illusion' Arguments." arXiv:2401.12631 (2024).** Argues that the illusion criterion rejects desirable explanations and that the observed illusions are artifacts of training/evaluation paradigms. — [arXiv](https://arxiv.org/abs/2401.12631)
  - **Grant, Han, Tartaglini, Potts. "Addressing divergent representations from causal interventions on neural networks." arXiv:2511.04638 (2025).** Common interventions push representations off-distribution. "Harmless" divergences lie in the behavioural null space; "pernicious" ones activate hidden pathways. A Counterfactual Latent loss mitigates this. — [arXiv](https://arxiv.org/abs/2511.04638)

### Inferences
- **Evidence leaning H1 (separable carriers):**
  - The prior/hallucination subspace can be projected out without harm (Nullu, ProjectAway).
  - Circuits are modality-specific (Nikankin).
  - Image tokens carry the causal effect and text tokens carry none (Nooralahzadeh).
  - Probe confidence is identical for successes and failures (Nooralahzadeh).
  - Native-model image/text residuals are near-orthogonal (Narrow Gate).
- **Evidence leaning H2 (shared/overlapping directions):**
  - LLaVA image–text cosine rises to about 0.5 late (Narrow Gate).
  - Text-derived steering vectors move visual task performance (Gan et al.).
  - Steering is asymmetric and order-dependent (PvP, Lee et al.).
  - Prior → visual answer competition happens in the same logit-lens readout (PvP, MAC).
- **Reconciliation that fits all of the above:** visual-presence evidence is written into question tokens by object-specific image→question attention around the middle layers (Zhang et al.) in directions that are **largely but not fully** orthogonal to caption content. The caption mainly shifts a **low-dimensional arbitration/readout axis** (last token, late layers, a few heads). This predicts "H1 at the encoding site, H2 at the readout." It can be tested with the experiments below.
- **Methodological caution:** if we test H2 by patching the caption-shift subspace into the visual-probe subspace, the Makelov illusion and the Grant divergence warning apply. Check that the patched component is not mostly in the null space of downstream readout. Report both the projection onto the probe's own row space and the behavioural effect.

### Gaps
- I found no published measurement of cosine or principal angles between a "caption-claims-X" direction and an "X-is-visible" direction in any VLM.
- The precise construction of the VTI and ICT directions was not re-verified in this session; it comes from memory.
- I found no 2025–2026 paper applying subspace activation patching (DAS or similar) specifically to VLM text-vs-image conflict.

---

## Suggested experiments for our probe (drawn from the papers above)

1. **Probe-transfer test** (no paper found that does this; most direct H1/H2 discriminator).
   - Train the presence probe on no-caption inputs and test it on false-caption inputs, keeping weights and threshold fixed. Report AUROC and also the **shift in mean logit along the probe direction** (d′, bias shift).
   - H1 predicts both are unchanged. H2 predicts AUROC is preserved but the bias shifts toward "present" (partial overwrite along w), or AUROC drops.
   - Inspired by Orgad et al. (non-generalization) and Nooralahzadeh et al. (equal encoding in successes and failures).
2. **Angle measurement.** At each layer, compute the caption shift Δ_cap = mean(h | caption X) − mean(h | neutral caption) at the object's question tokens, holding the image fixed.
   - Report cos(Δ_cap, w_probe), and the principal angles between the top-k PCs of the caption-induced shift and the top-k PCs of the visible-vs-absent difference.
   - Mean-centre first: the gap has a constant offset component (ReAlign 2602.07026).
   - H1 predicts cos ≈ 0. H2 predicts significant alignment, especially in late layers, where the Narrow Gate LLaVA cosine rises.
3. **Linear concept erasure** (Nullu/ProjectAway-style). Erase the caption-presence direction(s) (LEACE/INLP, or a Nullu-style SVD "caption space") and re-test probe accuracy.
   - H1: unchanged. H2: drops.
   - Conversely, project out the probe direction and check whether caption-following behaviour changes. If it does, they share a readout.
4. **Locate the write with attention knockout** (Zhang et al. 2411.18620). Block question-tokens→object-patches around layer ~10, and separately block question-tokens→caption tokens. Re-measure probe accuracy.
   - Under H1, blocking the caption route changes behaviour but not probe separability. Blocking the image route kills separability.
5. **Full-sequence vs last-token patching** (Nooralahzadeh et al.). Patch image-token states or question-token states from the visible run into the absent run under the same false caption, and measure output flips.
   - Expect last-token patching to be weak. Use the Makelov/Grant controls (check null-space components and divergence).
6. **Logit-lens / arbitration crossover** (PvP, MAC). Track the "yes" vs "no" logit gap per layer under caption vs no caption to find where the caption takes over.
   - Expect this to sit downstream of the layer where probe AUROC saturates.
7. **Ordering (Appendix O).** Deng et al. and Lee et al. show that text-before-image increases text bias and that order can flip the winning modality.
   - Rerun items 1–2 with caption→image→question vs image→caption→question (and the question first), and check whether the caption-shift angle and the probe-transfer bias change with order.
   - In a causal decoder, a caption placed **after** the image cannot influence image-token states. Then H1 at image tokens is guaranteed by construction, and any probe change at question tokens must come through attention mixing. This is a clean H1/H2 lever.
8. **Mismatch probe.** Following IMAVB (2605.13737) and SpARE, train a probe for "caption contradicts image." If it is decodable, the caption and visual variables are jointly and separably present, which argues against full overwrite.
9. **Caption delivered as pixels** (typographic, Qraitem et al.). Render "There is a X" into the image. This tests whether the separation depends on the caption arriving through the text channel.
10. **Confound controls** (HaloProbe). The caption repeats the object word, so control for token position and lexical repetition. Use a Naive Bayes / bag-of-words baseline as in Mirage Probes.
