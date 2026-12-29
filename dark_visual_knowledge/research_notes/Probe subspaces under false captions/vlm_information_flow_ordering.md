# Information flow from image tokens to text/answer positions in VLMs, prompt-ORDER effects, and visual-vs-caption subspaces (annotated bibliography)

Scope: mechanistic work on how image information reaches the answer (direct vs text-relayed routes), how image/text/question order changes behaviour and routing, and whether conflicting text and visual evidence share representational subspaces. Written for two experiments: (1) object-region attention knockout across groups of positions in Qwen3-VL-4B/8B under five prompt orders (I-C-Q baseline; I-Q-C, C-I-Q, Q-I-C, C-Q-I), and (2) Sec. 7: are a false caption and the visual evidence in disjoint or overlapping subspaces?

Verification legend: **[V-abs]** = title/authors/ID/date checked on the arXiv abstract page this session; **[V-full]** = numbers checked in the full HTML this session; **[V-venue]** = venue checked on CVF/ICLR/NeurIPS page or search result for it; **[S]** = details only from search-result snippets, not opened; **[M]** = bibliographic data from prior knowledge, not re-fetched this session (standard, widely cited IDs, but re-check before citing in the paper).

---

## Q1. Attention-knockout / information-flow studies in MLLMs (does later text relay image information?)

### Takeaway
Every causal-flow study since late 2024 finds that, with the image placed before the text, much (often most) of the image's effect on the answer goes **image → text/question tokens (lower-to-middle layers) → last/answer position**, with the direct image → answer edge mattering little in LLaVA-style models. The 2026 "Pathways" paper (main model: Qwen3-VL-4B) shows the direct and text-mediated routes both exist, that the task and prompt format pick between them, and that models switch to the other route when one is ablated. That matches the user's "direct" vs "relay" split closely and is the most important prior work for appendix O.

### Cited Findings

**Zhang, Yadav, Han, Shutova. "Cross-modal Information Flow in Multimodal Large Language Models." CVPR 2025; arXiv:2411.18620.** [V-full, V-venue]
- Method: attention knockout (from Geva et al. 2023) blocks edges between token groups (image, question, last position; image split into question-related object patches vs "other" patches) over a window of k=9 layers. They measure the relative change in the predicted answer's probability. Data: GQA (ChooseAttr, ChooseCat, ChooseRel, CompareAttr, LogicalObj, QueryAttr). Models: LLaVA-1.5-13b main; LLaVA-1.5-7b, LLaVA-v1.6-Vicuna-7b and Llama3-LLaVA-NeXT-8b in the appendix. — [arXiv HTML](https://arxiv.org/html/2411.18620v2); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Cross-modal_Information_Flow_in_Multimodal_Large_Language_Models_CVPR_2025_paper.pdf)
- Blocking image→question causes about a 60% average drop in layers ~0–4, which mainly uses the "other" (whole-image) patches. A second drop of about 21% around layer 10 mainly uses the **question-related object patches**. — [arXiv HTML](https://arxiv.org/html/2411.18620v2)
- Blocking question→last costs up to about 30% (ChooseAttr). **Direct image→last flow is negligible**, apart from a slight effect for QueryAttr. — [arXiv HTML](https://arxiv.org/html/2411.18620v2)
- Image came first in all their prompts. The authors say explicitly that question tokens are the intermediary that carries integrated visual information to the last position. — [arXiv HTML](https://arxiv.org/html/2411.18620v2)

**Salazar, Frank, Oneata, Elliott, Fierro. "Pathways of Visual Information Flow in Vision-Language Models." arXiv:2607.03358 (v1 3 Jul 2026, v2 22 Oct 2026); no venue listed.** [V-abs, V-full]
- Method: causal patching (corrupted-input patching, restoring text vs image positions) plus attention knockouts. Tasks: synthetic and natural recognition, relations and localization. Main model **Qwen3-VL-4B**; also InternVL3.5-4B and LLaVA-1.5-7B; the appendix replicates on Qwen3-VL-8B/32B. — [abs](https://arxiv.org/abs/2607.03358); [HTML](https://arxiv.org/html/2607.03358v2)
- Two routes: a **direct pathway**, where information stays in the image tokens and the final token reads it out in later layers, and a **text-mediated pathway**, where information moves to the query tokens first and the final token then reads it out. The task decides which route is used, and "data distribution and prompt design" change it. When the direct route is ablated, models fall back to the text-mediated one. — [abs](https://arxiv.org/abs/2607.03358)
- All-layer text patching on Qwen3-VL-4B, as % of predictions following the text vs the image: synthetic recognition 0/100; synthetic relations 98/2; synthetic localization 0/100; natural recognition 3.3/96.7; natural relations 91.4/8.6; natural localization 89.9/10.1. — [HTML](https://arxiv.org/html/2607.03358v2)
- Knockouts on Qwen3-VL-4B: image→last ≈0 or slightly positive (e.g. +3.6 for natural localization); image→text −10.5 (synthetic relations), −34.9 (natural relations), −18.3 (natural localization); text→last only −1.5 to +2.1. — [HTML](https://arxiv.org/html/2607.03358v2)
- Prompt format: for object recognition, the "open" protocol (one-word answer) uses the direct route. The "choices" protocol (answer options listed in the prompt) produces substantial text restoration, i.e. text-mediated routing. Paraphrases that keep the format do not change the route. — [HTML](https://arxiv.org/html/2607.03358v2)
- **Delimiter tokens (e.g. `<|vision_end|>`) were excluded from both the image and text sets and never patched.** The authors suggest information may flow through these unblocked special tokens, which could explain why text→last knockouts cost so little. They leave this to future work. No question-before-image experiment. — [HTML](https://arxiv.org/html/2607.03358v2)

**Kaduri, Bagon, Dekel. "What's in the Image? A Deep-Dive into the Vision of Vision Language Models." CVPR 2025; arXiv:2411.17491.** [V-venue; details S]
- Attention knockout on LLaVA-1.5-7B (supplement: InternVL2-76B). Query-token representations (e.g. "describe the image") store **global image information**: the model can describe the image from those tokens alone, without access to the image tokens. Cross-modal flow is concentrated in the middle layers (~25% of layers). Fine-grained object and attribute details are pulled **directly and spatially locally** from image tokens. — [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Kaduri_Whats_in_the_Image_A_Deep-Dive_into_the_Vision_of_CVPR_2025_paper.html); [arXiv](https://arxiv.org/abs/2411.17491v1)

**Neo, Ong, Torr, Geva, Krueger, Barez. "Towards Interpreting Visual Information Processing in Vision-Language Models." ICLR 2025; arXiv:2410.07149.** [V-venue; numbers from S. The author list beyond Neo is M; check it.]
- On LLaVA, ablating object-specific image tokens drops object-identification accuracy by more than 70%, so object information is localized at the object's patch positions. Attention-knockout ("attention flow blocking") shows the model pulls object information from the object tokens in middle-to-late layers and reads it out at the last position, as in text factual recall. In logit lens at the best layer, only ~6.5% of visual tokens decode to the correct class. — [arXiv](https://arxiv.org/abs/2410.07149v1); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/900fb3439e4968df79a6f2bfedec49cd-Abstract-Conference.html)
- Conflict with Zhang et al.: Neo et al. find meaningful object→last-position flow, while Zhang et al. find direct image→last flow negligible. Task differences (object ID vs GQA reasoning) are a plausible reason. — sources above

**Basu, Grayson, Morrison, Nushi, Feizi, Massiceti. "Understanding Information Storage and Transfer in Multi-modal Large Language Models." NeurIPS 2024; arXiv:2406.04236.** [V-venue via search; author list M]
- MultiModalCausalTrace on LLaVA and multimodal Phi-2, using VQA-Constraints (9.7K questions annotated with constraints). Storage is in **early-layer** MLP and self-attention blocks, unlike mid-layer MLPs in text LLMs. A **consistent small subset of visual tokens** carries image information to these causal blocks. They also propose the MultEdit editing method. — [arXiv](https://arxiv.org/abs/2406.04236); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0dfe31d6e703e138d46a7d2fced38b7c-Abstract.html)

**Lin et al. "Boosting Multimodal Large Language Models with Visual Tokens Withdrawal for Rapid Inference" (VTW). AAAI 2025; arXiv:2405.05803.** [S]
- "Information from visual tokens migrates to subsequent text tokens through several layers of attention." On LLaVA-1.5-7B, dropping all visual tokens after a chosen layer (~layer 16 on MME) keeps performance and cuts compute by over 40%. This is direct evidence for text-token relay. — [arXiv](https://arxiv.org/abs/2405.05803v3); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/32567/34722)

**Chen et al. "An Image is Worth 1/2 Tokens After Layer 2" (FastV). ECCV 2024; arXiv:2403.06764.** [M]
- Image tokens receive very little attention after the first ~2 layers in LLaVA-style models, and pruning ~50% of image tokens after layer 2 costs little accuracy. Consistent with image information being absorbed into text and other positions early.

**Kang, Kim, Kim, Hwang. "See What You Are Told: Visual Attention Sink in Large Multimodal Models." ICLR 2025; arXiv:2503.03321.** [V-venue via search]
- A few visual tokens with massive activations in specific hidden dimensions attract high attention ("visual attention sink"), but removing them does not hurt performance. VAR moves attention from sinks to image tokens and improves performance without training. — [arXiv](https://arxiv.org/abs/2503.03321); [ICLR](https://iclr.cc/virtual/2025/poster/30795)

**Geva, Bastings, Filippova, Globerson. "Dissecting Recall of Factual Associations in Auto-Regressive Language Models." EMNLP 2023; arXiv:2304.14767.** [M]
- Origin of the attention-knockout method (block the attention edges from position set A to set B in a window of layers, then measure the change in answer probability). Factual attributes are enriched at the subject's last token in early-middle MLPs, and attention heads extract them to the last position in upper layers. Every MLLM knockout paper above adopts this method.

**Huynh, Cohen, Yeung-Levy, Doveh. "Back to the Question: Tracing Visual Distraction Through Text Tokens." arXiv:2611.15039 (Nov 2026).** [V-abs]
- Knockouts in Qwen2.5-VL show that distractor images harm reasoning through **middle-layer distractor-image→text connections**, not mainly through the answer position. With 5 distractors, a consistency-regularization fix improves circular accuracy by 16 pp on average over five benchmarks. — [abs](https://arxiv.org/abs/2611.15039). The search snippet says the knockouts were in layers 9–17 of Qwen2.5-VL-7B and restored ~47% of distractor failures [S] — [HTML](https://arxiv.org/html/2611.15039)

**Also relevant, not opened [S]:** "From Vision to Language: Investigating Causal Information Flow in Multimodal Decision-Making" (arXiv:2609.05149) applies layer-wise knockout from visual tokens to different text regions, and reports that Qwen2.5-VL depends more on vision access from specific linguistic elements — [arXiv](https://arxiv.org/html/2609.05149). "What Keeps Vision-Language Models Looking at the Image?" (arXiv:2607.12815) defines "knockout sensitivity" on Qwen2.5-VL-32B — [arXiv](https://arxiv.org/html/2607.12815).

### Inferences
- The user's I-C-Q result (no caption: direct route through question/answer positions; with "There is a X.": relay through the caption and vision-end token) fits Pathways' finding that prompt content switches the route. A caption that names an object plays the role of Pathways' "choices" text: it gives the model an image-conditioned text slot that can hold the object information, as Kaduri et al.'s query tokens and Zhang et al.'s question tokens do.
- The **vision-end token** relay is new relative to Pathways, which explicitly left delimiters unpatched and guessed they might carry flow. The user's result fills that gap. Cite Pathways when stating it.
- Pathways' fallback finding means single-group knockouts **under-estimate** a route's importance when the other route can compensate. For each order, report the knockout of the union (caption ∪ vision-end ∪ question ∪ answer) as well as each group alone, and check whether the effects add up.
- Neo vs Zhang suggests a yes/no presence question about one object region behaves more like Neo's object-identification setting (direct readout possible) than Zhang's compositional GQA questions. That fits the user finding a direct route without a caption.

### Gaps
- None of these papers studies a **context caption** that asserts an object, as opposed to a question or answer choices. The user's caption-relay result appears new.
- Exact layer windows and per-layer numbers for Pathways were only in figures; not extracted.
- Neo et al. and Basu et al. author lists and FastV/Geva details come from memory [M]. IDs are standard, but re-check before citing.

---

## Q2. Prompt/position ORDER effects in VLMs (image before/after text, question before image)

### Takeaway
The most directly relevant paper, "Ask Twice, Look Twice" (ECCV 2026 workshop), ran the user's kind of all-layer answer-position knockout on **Qwen3-VL-8B**. With the question after the image, the answer reads the question (and gets image information through it). With the question before the image, the answer bypasses the question and **reads the image directly**, while the question **rewrites the image-patch representations** toward question concepts. For text placed before the image, CVPR 2025 work finds that text-before-image **increases** reliance on text over conflicting visual evidence.

### Cited Findings

**Abhinandan, Galeotti, Ramanan, Gare. "Ask Twice, Look Twice: Prompt Echoing Resolves the Question-First Paradox in Vision-Language Models." arXiv:2607.15565 (v1 17 Jul 2026, v2 3 Sep 2026); accepted at the eXCV Workshop, ECCV 2026.** [V-abs, V-full]
- Models: **Qwen3-VL-8B** (primary), Qwen2.5-VL-7B, InternVL3-8B, LLaVA-1.5-7B, Gemma-3-27B. Benchmarks: NaturalBench and Winoground. Orders: STI (system, text/question, image = question-first), SIT (image-first), STIT (question echo), SITIT (image echo). — [HTML](https://arxiv.org/html/2607.15565)
- NaturalBench group accuracy (STI / SIT / STIT / SITIT): Qwen3-VL-8B .270/.351/.350/.374; Qwen2.5-VL-7B .102/.277/.191/.276; InternVL3-8B .276/.355/.365/.393; LLaVA-1.5-7B .000/.123/.120/–; **Gemma-3-27B .232/.226/.253/.255 (no significant order effect)**. The question-first deficit is up to 17.5 group-accuracy points. Echo gains up to +19 on Winoground. — [HTML](https://arxiv.org/html/2607.15565); [abs](https://arxiv.org/abs/2607.15565)
- **Knockout, Qwen3-VL-8B, 250 yes/no pairs, −∞ pre-softmax bias on the answer position's edges at all 36 layers:** SIT answer→question −0.056 (p≈.003); SIT answer→image 0.000; STI answer→question +0.004 (n.s.); **STI answer→image −0.096 (p≈.001)**; random same-size span ≤0.008. Severing the answer from the whole post-question span in STI: −0.204. Clean accuracy .576 (STI) and .588 (SIT). — [HTML](https://arxiv.org/html/2607.15565)
- Perception: under STI, image-patch states move further from the image-only encoding (mean cosine 0.86, down to 0.62 for the most affected patches) than under SIT (0.91). Logit lens shows STI patches decoding to question concepts. The answer's attention to the image peaks at 0.237 (STI) vs 0.094 (SIT), and to the question at 0.068 vs 0.148. On 150 selected disagreement pairs, STI commits to a wrong image-anchored token in 41% of cases vs 2% for SIT. — [HTML](https://arxiv.org/html/2607.15565)
- The paper only places the system prompt and the question before the image, not other context (Appendix H, "System-first helps", not read). — [HTML](https://arxiv.org/html/2607.15565)

**Deng, Cao, Chen, Hooi. "Words or Vision: Do Vision-Language Models Have Blind Faith in Text?" CVPR 2025; arXiv:2503.02199.** [V-venue via search]
- Ten VLMs on four vision-centric tasks with conflicting or corrupted text. Models over-trust text ("blind faith in text"). **Putting text tokens before image tokens makes the text bias worse**, which the authors attribute to positional biases inherited from the LLM. Text bias grows with the text's relevance, and larger LLMs reduce it only slightly. SFT with text augmentation mitigates it. — [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Deng_Words_or_Vision_Do_Vision-Language_Models_Have_Blind_Faith_in_CVPR_2025_paper.html); [arXiv](https://arxiv.org/abs/2503.02199v1)

**Zhang, Zhang, Ma, Yu, Yao. "Replay Before You Reply: Second-Look Prompting for Unified Multimodal Encoding." arXiv:2611.30909 (Nov 2026).** [V-abs]
- Under causal attention, the modality encoded first sees only part of the input. Repeating the image–question pair gives the second copy a unified encoding, and the question guides where the second image attends. This improves the average of all 12 models tested (9 open, 3B–72B; 3 proprietary) on 12 benchmarks, by up to +5.6 (Gemini 3 Flash, MATH-Vision). Even a blank image in the repeat helps ("prefill scratchpad"). — [abs](https://arxiv.org/abs/2611.30909). A search snippet says ⟨T,V⟩ averages lower than ⟨V,T⟩ for every tested model [S] — [bytez](https://bytez.com/docs/arxiv/2611.30909/paper)

**Wardle, Susnjak. "Image First or Text First? Optimising the Sequencing of Modalities in LLM Prompting and Reasoning Tasks." arXiv:2410.03062 (Oct 2024).** [V-abs]
- Three commercial models. Order strongly affects simple single-image tasks and matters less for complex multi-image tasks. Models struggle to re-incorporate earlier information in multi-step reasoning. — [abs](https://arxiv.org/abs/2410.03062). Snippet details [S]: image-first was best on one dataset and inline images were best on M3Exam; for one question type, ChatGPT dropped from 67% to 32% when the image moved after the text — [HTML](https://arxiv.org/html/2410.03062v1)

**Other ordering leads [S]:** "Keep Images in Sight: Visual Position Re-Anchoring for Long-Context MLLMs" (arXiv:2611.15100) reports that several checkpoints do better with more text before the image at a fixed budget — [arXiv](https://arxiv.org/pdf/2611.15100). The radio-astronomy prompt-sensitivity study (arXiv:2509.02615) attributes image-order sensitivity to positional attention biases favoring earlier tokens — [arXiv](https://arxiv.org/html/2509.02615).

### Inferences: predictions for the four new orders (Qwen3-VL), to check against results
- **Q-I-C (question, image, caption):** Ask Twice predicts the answer reads the **image (and post-question span) directly**, and the question tokens cannot relay (they precede the image). Because the caption follows the image, it can still read the object region, so a caption relay is possible. Expect knockout mass to split between answer/end positions and the caption, with ~0 from the question. The question also changes the patches themselves (cosine 0.86).
- **C-I-Q and C-Q-I (caption before image):** the caption tokens **cannot attend to the image**, so a caption relay is impossible by construction. The caption's claim instead enters the **image-token states** (patches drift toward the text concepts, per Ask Twice's STI analysis). Main confound: blocking attention to the object-region tokens then removes visual evidence **and** caption content written into those tokens. The knockout effect should be read as "object-region states" (vision + caption-conditioned), not pure vision. A clean control: also knock out object-region→caption-reading by comparing with the same order without a caption. Blind Faith predicts text-first orders give the **largest caption-following behaviour**. C-Q-I additionally places the question before the image, so per Ask Twice the answer should read the image directly, and the question may barely be read.
- **I-Q-C (caption last):** the caption is the last content before the answer and can read the image. Expect the caption/vision-end relay to remain and possibly strengthen (nearest to the answer). Recency literature (Q3) predicts stronger caption influence than I-C-Q, while Blind Faith predicts weaker influence than C-first orders. These two predictions conflict, and the experiment can separate them.
- Order effects may be weaker or absent in Gemma 3 (Ask Twice: STI ≈ SIT for Gemma-3-27B). Worth checking if the Gemma replication is extended.
- Methodologically, Ask Twice's all-36-layer −∞ answer-edge knockout matches the user's design, so its numbers can be cited as a direct baseline for Qwen3-VL-8B.

### Gaps
- No paper found that varies the position of a **declarative context claim** ("There is a X.") relative to image and question while measuring routing. This appears to be an open gap the user's appendix O would fill.
- Ask Twice's Appendix H and its per-layer knockouts were not read.

---

## Q3. Recency/primacy of context claims relative to the question; positional effects in knowledge conflict

### Takeaway
Text-LLM work shows U-shaped position effects (best at start or end, worst in the middle) and recency/repetition biases when contexts conflict. For VLMs, the only direct order-vs-conflict result found (Blind Faith) points the other way: text **before** the image is followed more. No paper found that cleanly moves a misleading claim before vs after the question.

### Cited Findings
- **Liu et al. "Lost in the Middle: How Language Models Use Long Contexts." TACL 2024; arXiv:2307.03172.** [M] Multi-document QA accuracy is U-shaped in the gold document's position: highest at the beginning and end, lowest in the middle.
- An EMNLP 2025 main-track paper places contradictory "needles" in long documents and varies position and repetition. Models rarely flag the contradiction and show consistent biases toward **repetition and recency**; retrieval is highest at the context's start and end. [S; title not confirmed] — [ACL Anthology PDF](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.1742.pdf)
- An ACL 2026 Findings paper on multi-hop QA position bias says performance is governed by the position of the least visible piece of evidence, and misleading cues hurt entity-centric tasks more than event-centric ones. [S; full title not confirmed] — [ACL Anthology PDF](https://aclanthology.org/2026.findings-acl.202.pdf)
- **"What Is Seen Cannot Be Unseen: The Disruptive Effect of Knowledge Conflict on Large Language Models." arXiv:2506.06485.** [S] Conflicts barely affect tasks that need little parametric knowledge, and performance is better when context and memory agree. — [arXiv](https://arxiv.org/html/2506.06485v1)
- **Wu, Wu, Zou. "ClashEval: Quantifying the tug-of-war between an LLM's internal prior and external evidence." arXiv:2404.10198.** [S/M] The less confident the model's prior, the more it adopts wrong context, and the more the context deviates from the prior, the less it is adopted. — [arXiv](https://arxiv.org/html/2404.10198v2)
- VLM side: Deng et al. (CVPR 2025) report text-before-image increases text bias — [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Deng_Words_or_Vision_Do_Vision-Language_Models_Have_Blind_Faith_in_CVPR_2025_paper.html). Ask Twice finds the question is "barely attended" by the answer when it sits before hundreds of image tokens — [HTML](https://arxiv.org/html/2607.15565).

### Inferences
- Two competing hypotheses for caption position: (a) **recency** (I-Q-C caption closest to the answer → most caption-following), and (b) **primacy/text-first bias plus image-token contamination** (C-I-Q, C-Q-I → most caption-following, because the caption shapes how the image is encoded). Ask Twice's mechanism favours (b) for any text placed before the image.
- ClashEval suggests caption influence should depend on how visible the object is (prior confidence). Stratifying order effects by visual-evidence strength (e.g. object area) would link to that literature.

### Gaps
- No verified study of a misleading claim's position relative to the question in VLMs, or in LLMs with an explicit before- vs after-question manipulation. Two Anthology items above have unconfirmed titles.

---

## Q4. 2025–2026 internals work on Qwen2/2.5/3-VL, InternVL, Gemma 3

### Takeaway
There is now a cluster of 2026 mechanistic papers on Qwen-VL. For the user's setting, the key ones are Pathways (Qwen3-VL-4B, direct vs text-mediated routes) and Ask Twice (Qwen3-VL-8B, order × knockout). The LENS geometry paper reports that Qwen3-VL mixes modalities differently from LLaVA (early mixing, then re-segregation, then late recombination), which bears on Q5.

### Cited Findings
- Pathways (Qwen3-VL-4B/8B/32B, InternVL3.5-4B) — see Q1 — [HTML](https://arxiv.org/html/2607.03358v2)
- Ask Twice (Qwen3-VL-8B, Qwen2.5-VL-7B, InternVL3-8B, Gemma-3-27B) — see Q2 — [HTML](https://arxiv.org/html/2607.15565)
- Back to the Question (Qwen2.5-VL; middle-layer distractor→text connections) — [abs](https://arxiv.org/abs/2611.15039)
- **"Through the LENS: Local Geometric Decomposition of Vision-Language Model Representations." arXiv:2608.00561.** [S] In LLaVA, visual and textual neighbourhoods start separated and interleave progressively toward the output. **Qwen3-VL shows early mixing, partial re-segregation, and late recombination**, which the authors link to injecting visual features into early layers (DeepStack). — [arXiv](https://arxiv.org/pdf/2608.00561)
- **Nooralahzadeh, Rohanian, Zhang, Fürst, Stockinger. "Arbitration Failure, Not Perceptual Blindness: How Vision-Language Models Resolve Visual-Linguistic Conflicts." arXiv:2604.09364 (Apr 2026).** [V-abs] Ten VLMs; details in Q5. — [abs](https://arxiv.org/abs/2604.09364)
- **Zhang (Genpei). "Encoded but Disconnected: Decomposing Vision-Language Model Failures under a Patching Null." arXiv:2610.00024 (Sep 2026).** [S] LLaVA-1.5-7B, Qwen2.5-VL-7B, InternVL3-8B; details in Q5. — [arXiv](https://arxiv.org/pdf/2610.00024)
- **"Seeing but Not Believing: Probing the Disconnect Between Visual Attention and Answer Correctness in VLMs." arXiv:2510.17771; ICLR 2026 (per mlanthology).** [S] Shallow layers attend mainly to text, and deeper layers sparsely but reliably attend to evidence regions. VLMs often attend to the right evidence while answering wrongly. Training-free evidence-region attention masking improves LLaVA, Qwen, Gemma and InternVL. — [arXiv](https://arxiv.org/abs/2510.17771); [mlanthology](https://mlanthology.org/iclr/2026/liu2026iclr-seeing/)
- Gemma 3 is an outlier in two papers: no order effect in Ask Twice, and the subspace reading fails in Believing Is Seeing (a random subspace reverses more image-wins than the fitted one). — [Ask Twice](https://arxiv.org/html/2607.15565); [Believing](https://arxiv.org/html/2611.36891)

### Inferences
- Qwen3-VL's DeepStack injection of visual features into early LLM layers (as interpreted by LENS) may mean image information is partly present in non-image positions' residuals via a different mechanism than attention. If DeepStack adds visual features **only at visual token positions** (as in the Qwen3-VL design), attention knockout to image tokens still blocks it. Confirm this in the Qwen3-VL code when writing appendix O.

### Gaps
- Qwen3-VL's DeepStack mechanics were not verified from the Qwen3-VL technical report in this session.
- No Gemma-4 internals work found.

---

## Q5. Sec. 7: are a false caption and the visual evidence in disjoint or overlapping subspaces? (incl. subspace activation patching)

### Takeaway
The literature consistently finds that **visual evidence remains linearly decodable** when text or a prior wins the output. Probe accuracy is similar for correct and failed cases, and probes beat the model's verdict by 6–41 points. But decodability does not imply disjointness or causal use. Causal work locates the conflict at an **arbitration/read-out stage** (image tokens → answer position in the second half of the network), not at the encoding. Subspace-patching results must be checked against the Makelov et al. illusion. No paper directly measured the overlap between a false-caption direction and the visual-evidence subspace, so the user's question is open. Both "disjoint" and "text pollutes part of the visual subspace" are consistent with a successful probe; distinguishing them needs geometric and calibration tests (below).

### Cited Findings

**Makelov, Lange, Nanda. "Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching." ICLR 2024; arXiv:2311.17030 (earlier: NeurIPS 2023 ATTRIB workshop).** [V-abs; ICLR venue via search]
- Patching along a subspace can change outputs because it **activates a dormant parallel pathway** in another, causally disconnected subspace, giving an "illusory sense of interpretability". Shown in a toy example, IOI and factual recall. The illusion explains the mismatch between rank-1 fact-editing success and fact localization. IOI provides a positive case where the subspace is faithful. — [abs](https://arxiv.org/abs/2311.17030); [ICLR poster](https://iclr.cc/virtual/2024/poster/19100); [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf)
- [M, check in the paper] The diagnostic decomposes a patching direction into a component in the **nullspace** of downstream weights (dormant, no direct effect) plus a **rowspace** component. An illusory direction combines a variable-correlated but output-disconnected direction with a dormant one. A later summary says the authors recommend patching in bottlenecks, especially the residual stream, to reduce the risk [S] — [MATS summary](https://www.matsprogram.org/research/is-this-the-subspace-you-are-looking-for-an-interpretability-illusion-for-subspace-activation-patching)

**Nooralahzadeh et al. "Arbitration Failure, Not Perceptual Blindness." arXiv:2604.09364.** [V-abs]
- Ten VLMs; layer-wise logit-lens "Multimodal Arbitration Crossover" (MAC); full-sequence patching; linear and SAE steering. Visual attributes are linearly decodable from early layers (**AUC > 0.86**) and **equally well in failed and successful samples** ("Encoding–Grounding Dissociation"). The final-layer logit gap predicts grounding (ρ = 0.847); encoding strength does not. **Last-token patching has no effect**; full-sequence patching at MAC layers flips 60–84% of outputs. Image tokens carry almost all of the causal effect, text tokens almost none. Early-layer steering gains are at most +3.8%. — [abs](https://arxiv.org/abs/2604.09364)

**Vankadaru, DuTell. "Believing Is Seeing: How Vision-Language Models Decide to Believe an Image." arXiv:2611.36891 (Nov 2026).** [V-abs, V-full partial]
- Eleven models, eight architectures; image vs prior conflict (WHOOPS, NaturalBench). The contradicting **object region** drives the decision, and degrading an equal area elsewhere does not. Object evidence moves from image tokens to the answer position in the **second half** of the network, where a small set of heads writes it in (arbitration heads lie after a crossing depth at 53–74% of depth). Removing these heads shifts answers to the prior, and amplifying them recovers only 12–33% of overridden items. — [abs](https://arxiv.org/abs/2611.36891)
- Subspace: top-256 PCs of image-token residuals on the conflict sets. Patching this subspace into image tokens at layers 16–24 recovers ~2/3 of the edit effect (~9/10 of what the full residual recovers, no more than its variance share). **No smaller decision-specific subspace was found.** Projecting it out at the image tokens reverses **34–42% of image-wins but only 3–5% of prior-wins** (random or low-variance subspaces reverse almost none). At the answer position, removal reverses prior-wins at least as often as image-wins. Main analysis on LLaVA-NeXT, LLaVA-1.5, BakLLaVA; it holds on InstructBLIP, LFM2-VL, Fuyu, Emu3, LLaVA-1.5-13B and Qwen2.5-VL, fails on Gemma-3, and falls just short on Idefics2. A text-only answer direction injected on NaturalBench shifts conflicting items (+2.9 to +13.6 pts). — [HTML](https://arxiv.org/html/2611.36891)

**Hou, Qi, Ye, Du. "Seen but Overruled: Why Multimodal LLM Judges Miss Visual Errors and What Repairs Them." arXiv:2612.03224 (Dec 2026).** [V-abs]
- In all 11 open judges, a linear read-out of the hidden state ranks image–claim quadruples correctly **6–41 points** more often than the judge's own verdict. Judges misjudge 37–84% of 5,713 items. Patching path: **claim tokens read image information at mid-depth**, ten attention heads carry it, and **late MLPs write it into the score together with a response preference that outweighs it.** — [abs](https://arxiv.org/abs/2612.03224)

**Zhang. "Encoded but Disconnected: Decomposing VLM Failures under a Patching Null." arXiv:2610.00024.** [S]
- On LLaVA-1.5-7B, Qwen2.5-VL-7B and InternVL3-8B, errors split into Perception Failure, Encoded-but-Disconnected and Prior-Override (learnable above 60%). Mid-layer encodings of answers the model does not emit are **correlational, not causal**, under residual-stream and per-head patching. The only causal path found was one InternVL3 head (L20 H2). The author states that finer path or attribution patching could reopen the causal claim. — [arXiv](https://arxiv.org/pdf/2610.00024)

**Geometry of visual vs text representations.**
- **"The Narrow Gate: Localized Image-Text Communication in Native Multimodal Models." arXiv:2412.06646.** [S] In native multimodal models (Chameleon, Emu3), text and image spaces stay largely separate; in Chameleon, image and text vectors are nearly orthogonal across layers. In LLaVA, alignment increases with depth. Image-to-text communication goes through a single token ("narrow gate"), which can be edited. — [arXiv](https://arxiv.org/html/2412.06646v3)
- **"Process then Retrieve: Investigating the Origins of the Modality Gap in VLMs." arXiv:2611.09897.** [S] PaliGemma-3B: projected visual features start in a subspace **nearly orthogonal** to the text embedding space. Text states are refined continually, while visual states stay relatively stable and are integrated late. — [arXiv](https://arxiv.org/html/2611.09897)
- **HulluEdit (arXiv:2602.22727).** [S] Builds an anti-prior subspace **inside the orthogonal complement of a visual-evidence subspace** to suppress hallucination without touching the visual component. This assumes prior/text and visual evidence can be separated linearly. — [arXiv](https://arxiv.org/pdf/2602.22727)
- **"Sparse Visual Thought Circuits in VLMs." arXiv:2603.25075.** [S] Visual features share a **non-orthogonal** basis (CosSim ≈ −0.33), and aggregating task-relevant features causes interference. This is a counterexample to clean disjointness. — [arXiv](https://arxiv.org/html/2603.25075v1)
- **"Vision Language Models are Biased." arXiv:2505.23941.** [S] Linear probes at several stages are near-perfect on abstract images, but on animal images accuracy falls through the LLM: "language models override this evidence with memorized knowledge." — [arXiv](https://arxiv.org/pdf/2505.23941)
- LENS (Qwen3-VL: early mixing, re-segregation, late recombination) — [arXiv](https://arxiv.org/pdf/2608.00561)

### Inferences: how to tell "disjoint" from "text pollutes part of the visual subspace"
- A probe that still decodes the visual truth under a false caption is predicted by **both** hypotheses. Arbitration Failure (equal AUC in success and failure) and Seen but Overruled (probe > verdict) show decodability survives conflict, but neither tests overlap. Encoded-but-Disconnected warns the decodable signal may not be causal.
- Believing Is Seeing gives the closest structural evidence: visual evidence acts in an image-token subspace, and the prior/text acts mainly at the answer position. That suggests the **loci differ (image tokens vs answer/caption positions)**, while competition happens at a shared read-out. "Separate at the source, overlapping at the read-out" is a reasonable working hypothesis. For caption-before-image orders, Ask Twice shows text rewrites the patch states, so partial pollution at the image tokens is plausible there and much less so for image-first orders.
- Concrete tests for Sec. 7 (all cheap given cached activations):
  1. **Shift-projection test.** Let Δ = h(false caption) − h(no caption) at the probe's layer and positions. Report ‖P_v Δ‖/‖Δ‖, where P_v projects onto the probe direction(s) or the top-k visual-evidence PCs. Compare with random directions of the same dimension. Disjoint predicts ≈ chance; partial pollution predicts above chance.
  2. **Principal angles** between the caption-shift subspace (PCA of Δ across items) and the visual-evidence subspace (PCA of h(object present) − h(object absent) without a caption, or the probe weights).
  3. **Calibration vs ranking.** If the caption pollutes the visual direction, the probe's logit **shifts** under the false caption even when AUC stays high, so the accuracy at a fixed threshold drops while AUC holds. Report both, plus the mean probe-logit shift. Arbitration Failure's dissociation is about AUC, so threshold accuracy adds information.
  4. **Train under one condition, test under the other** (probe trained without a caption, tested with a false caption, and vice versa). Transfer with an intercept shift only means a shared direction with an offset. Failed transfer means rotated or overlapping coding.
  5. **Causal check guarding against the Makelov illusion.** Ablate or project out the probe subspace (residual stream, object-region positions) and confirm the answer changes. Compare with random subspaces and with patching only the component of the direction in the rowspace of the downstream read-out (attention OV from those positions into the answer position). Report the share of the effect that survives restricting to the probe subspace, as Believing Is Seeing reports variance-matched controls.
  6. **Order interaction.** Run tests 1–3 for I-C-Q vs C-I-Q. Text-first should show more overlap at the object-region tokens (Ask Twice patch drift), giving a within-paper test of the pollution hypothesis.

### Gaps
- No paper found that measures the overlap between a **false-caption** shift and a visual-evidence probe subspace in a VLM. This is a genuine gap.
- No VLM-specific paper applying Makelov-style nullspace/rowspace diagnostics to subspace activation patching was found. A search surfaced "Seen but Unsaid" (arXiv:2611.21539), which cites Makelov et al., but it was not opened — [arXiv](https://arxiv.org/pdf/2611.21539).
- The Narrow Gate, Process then Retrieve, HulluEdit, Sparse Visual Thought Circuits, LENS and Encoded but Disconnected are snippet-only [S]; verify before citing numbers.
- Many 2026 items are unreviewed arXiv preprints, and their numbers have not been replicated independently.
