# Citation audit of `docs/RESEARCH_PLAN.md`

Issue #3. Every reference in plan §15, and in the "additional related work" line, was checked against a primary source on **2026-12-12**. The method details behind the in-text claims are in [`core-papers.md`](core-papers.md).

## Method

- **arXiv metadata**: title, full author list, first and latest version dates, and comment and journal-ref fields, fetched from the arXiv export API for all 51 unique arXiv IDs in the plan (every reference that has one; [9], [41], [50], [51] have none and were checked at their own sources). Earlier versions were fetched where a title had changed.
- **Venues** were checked on the venue's own record:
  - ACL Anthology pages for ACL papers.
  - OpenReview search for ICLR, NeurIPS, and workshop papers.
  - The MLSys proceedings page for AWQ.
  - The NeurIPS Datasets and Benchmarks proceedings for MATH.
  - IEEE Xplore (doc. 10363447, via search result) for Samsi et al.
  - ML Anthology for Dynasor-CoT and the ICLR 2022 author order of [40].
  - The conference banner in the PDF where present (COLM 2025 for [3], NeurIPS 2026 for [16]).
- **In-text claims.** Every number the plan attributes to [2]–[8], [11]–[14], [16]–[18], [26], [27], [31], [37], and [39] was checked against the paper text or abstract. All match, except where the tables below say otherwise.
- **Non-arXiv URLs** ([41], [50], [51], the CGRS AAAI page, the Dynasor blog, the HalluCitation PDF) were fetched and resolve to the cited item.

**Applied.** With the author's approval, every FIX and ADD below, the in-text changes, and the new reference CSV-Decode (as [52]) were applied to `docs/RESEARCH_PLAN.md` on 2026-12-12. The optional new references were added to its "additional related work" line. Audenaert (2007) was not added, because the plan states the TV-to-entropy point without that argument.

Status key: **OK** = verified as written. **FIX** = the plan is wrong and must change. **ADD** = correct but incomplete; add the missing field.

## Reference table

| Ref | ID / source | Status | Finding |
|---|---|---|---|
| [1] Sui et al. | arXiv:2503.16419 | OK | TMLR 2025 per arXiv comment |
| [2] DEER | arXiv:2504.15895 | OK | ICLR 2026 poster (OpenReview). Authors C. Yang, Q. Si, … (9) |
| [3] Liu et al. | arXiv:2504.04823 | ADD | Venue: COLM 2025 (PDF banner, arXiv comment) |
| [4] Lotfi et al. | arXiv:2606.00206 | OK | NeurIPS 2026 oral (OpenReview). The paper links only a blog post, no code |
| [5] Alimaskina, Rudas et al. | arXiv:2606.02011 | **FIX** | Not in the NeurIPS 2026 main track: it is a **NeurIPS 2026 Workshop ODI** poster (On-Device Intelligence: Foundation Models under Real-World Constraints). Appendix B compares a DEER-style trigger (see in-text fixes) |
| [6] EffiReason-Bench | arXiv:2511.10201 | OK | Instruct-only backbones confirmed |
| [7] OckBench | arXiv:2511.05722 | ADD | Authors: Z. Du, H. Kang, S. Han, T. Krishna, L. Zhu |
| [8] SpecExit | arXiv:2509.24248 | OK | 66% and 2.5× confirmed |
| [9] Dynasor-CoT | ML Anthology / OpenReview | ADD | ICLR 2025 Workshop FM-Wild confirmed. Authors: Y. Fu, J. Chen, Y. Zhuang, Z. Fu, I. Stoica, H. Zhang |
| [10] Certaindex | arXiv:2412.20993 | OK | NeurIPS 2025 poster; the plan uses the NeurIPS title. The arXiv titles differ: v1 "Efficiently Serving LLM Reasoning Programs with Certaindex", v2 "Efficiently Scaling LLM Reasoning with Certaindex". Cite the proceedings title |
| [11] EAT | arXiv:2509.26522 | OK | The 12–22% claim is in the abstract. Code: xidulu/EAT |
| [12] Zhang et al. | arXiv:2504.05419 | ADD | Code: AngelaZZZ-611/reasoning_models_probing. No venue found ("under review" in v1) |
| [13] LYNX | arXiv:2512.05325 | ADD | Authors: Ö. F. Akgül, Y. H. Kalaycı, R. Kannan, W. Neiswanger, V. Prasanna. Code: farukakgul/LYNX |
| [14] ROM | arXiv:2603.22016 | OK | v1 has 3 authors and v4 has 4, as the plan says. No venue. v4 backbones: Qwen3-8B, Qwen3-14B, Gemma-4-12B-it, R1-Distill-Qwen-32B, R1-Distill-Llama-8B (see in-text fixes) |
| [15] BLADE | arXiv:2607.28966 | OK | |
| [16] TERMINATOR | arXiv:2603.12529 | ADD | Venue: NeurIPS 2026 (camera-ready banner, arXiv comment). 14–55% and ">2× latency" confirmed |
| [17] DTSR | arXiv:2604.06787 | ADD | Venue: ACL 2026 Main (arXiv comment). 28.9–34.9% confirmed |
| [18] NoWait | arXiv:2506.08343 | OK | 27–51% confirmed |
| [19] s1 | arXiv:2501.19393 | OK | |
| [20] NoThinking | arXiv:2504.09858 | OK | |
| [21] GPTQ | arXiv:2210.17323 | OK | ICLR 2023 |
| [22] AWQ | arXiv:2306.00978 | OK | The plan's title matches the MLSys 2024 proceedings. The arXiv title omits "On-Device" |
| [23] SmoothQuant | arXiv:2211.10438 | OK | ICML 2023 |
| [24] FP8 Formats | arXiv:2209.05433 | **FIX** | Author list is wrong. The first five authors are P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey (15 in total). Judd, Kamalu, and Oberman are authors 9, 10, and 12 |
| [25] KIVI | arXiv:2402.02750 | OK | ICML 2024 |
| [26] FR-Spec | ACL 2025 long 198 | OK | 75% and 1.12× confirmed. The Anthology lists 14 authors, arXiv 12 |
| [27] VocabTrim | arXiv:2506.22694 | OK | The 314M / 128K / >30% example is in §1 of the paper |
| [28] DynaSpec | arXiv:2510.13847 | OK | |
| [29] "MicroSpec" | arXiv:2605.26444 | **FIX** | Retitled in v2 (2026-06-01): *NanoSpec: Accelerating Speculative Decoding using Minimalist In-Context Vocabularies*. Z. Chen et al. (6). The v1 title was "MicroSpec: … with Lightweight In-Context Vocabularies". Rename it in §2.3 as well |
| [30] Ben Shoham | arXiv:2603.05210 | OK | |
| [31] FlashHead | arXiv:2603.14591 | OK | All four numbers confirmed |
| [32] Entropic-Time Inference | arXiv:2603.03310 | ADD | Author: A. Kiruluta |
| [33] Entropy production rate | arXiv:2509.04492 | ADD | Authors: C. Moslonka, H. Randrianarivo, A. Garnier, E. Malherbe |
| [34] Entropy Sentinel | arXiv:2601.09001 | **FIX** | Retitled in v6 (2026-08-02): *Entropy Sentinel: Probing Entropy Traces for LLM Monitoring*. The plan has the v1 title |
| [35] Nguyen et al. | arXiv:2511.07694 | OK | |
| [36] Samsi et al. | arXiv:2310.03003 | OK | IEEE HPEC 2023 (IEEE Xplore 10363447) |
| [37] ML.ENERGY | arXiv:2505.06371 | ADD | Venue: NeurIPS 2025 **Datasets and Benchmarks** track (spotlight) |
| [38] Jin et al. | arXiv:2505.14733 | OK | |
| [39] Part-time Power | arXiv:2312.02741 | OK | 25% confirmed. The paper does not study the NVML energy counter (see in-text fixes) |
| [40] Efficiency Misnomer | arXiv:2110.12894 | ADD | ICLR 2022 confirmed. The proceedings author order is Dehghani, Tay, Arnab, Beyer, Vaswani; the plan uses the arXiv order. Use the proceedings order when citing the ICLR version |
| [41] LFM2.5 blog | liquid.ai | OK | URL resolves. Dropped from the matrix |
| [42] GSM8K | arXiv:2110.14168 | OK | |
| [43] MATH | arXiv:2103.03874 | OK | NeurIPS 2021 Datasets and Benchmarks track confirmed |
| [44] Let's Verify Step by Step | arXiv:2305.20050 | OK | |
| [45] GPQA | arXiv:2311.12022 | OK | |
| [46] LiveCodeBench | arXiv:2403.07974 | OK | |
| [47] HalluCitation | ACL 2026 long 2189; arXiv:2601.18724 | ADD | Title: *HalluCitation Matters: Revealing the Impact of Hallucinated References with 300 Hallucinated Papers in ACL Conferences*. Y. Sakai, H. Kamigaito, T. Watanabe |
| [48] DeepSeek-R1 | arXiv:2501.12948 | ADD | Also published in Nature 645, 633–638 (2025) (arXiv journal-ref) |
| [49] Qwen3 | arXiv:2505.09388 | OK | |
| [50] OpenReasoning-Nemotron-1.5B | model card | ADD | The card links three papers: OpenMathReasoning / AIMO-2 (arXiv:2504.16891), OpenCodeReasoning (arXiv:2504.01943), OpenCodeReasoning-II (arXiv:2507.09075). License CC-BY-4.0 confirmed. Cite the card plus arXiv:2504.16891 for the math data |
| [51] Nemotron-Nano-4B-v1.1 | model card | ADD | The card links Llama-Nemotron: Efficient Reasoning Models (arXiv:2505.00949) and the Minitron approach (arXiv:2408.11796). Cite arXiv:2505.00949 |

**Additional related work line (end of §15):**

| Item | Status | Finding |
|---|---|---|
| DiffAdapt | OK | arXiv:2510.19669, ICLR 2026 (arXiv comment) |
| Think Faster Than Words | ADD | ACL 2026 long 1330 confirmed. Full title: *Think Faster Than Words: Efficient LLM Chain-of-Thought Reasoning via Dynamic Shortcut Decoding*, F. Liu et al. |
| Don't Overthink It | OK | arXiv:2508.02120, L. Yue et al. |
| The Zero-Step Thinking | ADD | arXiv:2510.19176, NeurIPS 2025 Efficient Reasoning Workshop (arXiv comment) |
| CGRS | ADD | AAAI 2026 (vol. 40, no. 37). arXiv:2508.05337. J. Huang et al. *Efficient Reasoning for Large Reasoning Language Models via Certainty-Guided Reflection Suppression* |
| Kara | ADD | arXiv:2607.01237: *KARA: Efficient Reasoning LLM Serving via Sliding-Window KV Cache Compression*, S. Han et al. |
| *When Reasoning Meets Compression* (2025) | **FIX** | The plan gives no ID. It is arXiv:2504.02010, N. Zhang, E. Kwek, Y. Zhang et al. *When Reasoning Meets Compression: Understanding the Effects of LLMs Compression on Large Reasoning Models*. It benchmarks quantized, distilled, and pruned R1 models; no early exit |

**New references to add:**
- CSV-Decode, arXiv:2511.21702 (D. Liu, S. Wang, Y. Yu, H. Wang, B. Lengerich). Prior art for BEP's bounds; required.
- *Sequential Stopping Rules for LLM Reasoning*, arXiv:2612.04034 (T. D. Agbeyegbe, T. G. Agbeyegbe). Optional, related work.
- *What Does Chain-of-Thought Entropy Measure? A Channel Audit of Scaffolding, Routing, and Content*, arXiv:2609.25039 (M. Papamichalis, R. Ruane). Optional, for interpreting EAT.
- K. M. R. Audenaert. *A Sharp Fannes-type Inequality for the von Neumann Entropy.* J. Phys. A 40, 8127–8136 (2007). arXiv:quant-ph/0610146. Only if the paper uses the TV-to-entropy argument.

## In-text claims that need changing

1. **Gap G2 and [5] (plan §1.2, §2.2, §3 G2, §12.1).** [5] appendix B *does* evaluate a DEER-style uncertainty detector, as a loop-rescue trigger on Qwen3-32B / MATH-500 at 2-bit: accuracy 69 vs 73 for their detector, with no token, latency, or energy figures, and no Dynasor comparison. Replace "no comparison to DEER/Dynasor found (appendix should be re-checked)" with this finding. G2 still stands: no one evaluates the *savings* of early-exit methods across precisions.
2. **[5] venue** wherever it is called "NeurIPS 2026": change to "NeurIPS 2026 Workshop ODI".
3. **Part G novelty (plan §2.3, §6.4 "Differences from prior work", §12.1).** CSV-Decode already uses offline vocabulary clustering, centroid-plus-radius Cauchy-Schwarz logit bounds, sparse kernels, and fallback, certifying top-k and a TV bound on the softmax. BEP must be positioned as building on those bounds. Its contribution is two-sided entropy bounds and certified *exit decisions* on entropy statistics. Also acknowledge that a TV bound implies an entropy interval (continuity bound), so BEP's bounds must be shown to be tighter for the decision. The sentence "no prior work estimates entropy with certified bounds without computing the full LM head" is still literally true per the 2026-12-12 scan, but it must cite CSV-Decode next to it.
4. **ROM row (plan §2.1).** "Detection head on last-layer hidden states" should read "streaming detector (attention projector + recurrent cell) on a late layer (83–90% depth)". The models listed should be the five v4 backbones. Add "heads trained per backbone; none released".
5. **Energy counter (plan §6.5 item 1).** "This avoids the sampling error described by Yang et al. [39]" is our inference. [39] studies `nvidia-smi` power readings, not the cumulative energy counter. Reword it as an assumption to validate, for example against integrated `power.draw.instant` on a fixed workload.
6. **EAT row (plan §2.1)**, optional precision: the stopping signal is the entropy after `</think>` *plus a short answer prefix* for R1-Distill models (EAT appendix, Eq. 13). That matters for our main model.
7. **§15 header**: change "(updated 2026-11-19)" to "(re-checked 2026-12-12; see `docs/research/citation-audit.md`)".

## Unresolved

- [12] Zhang et al. and [13] LYNX have no venue. They are cited as arXiv preprints, which is correct as of 2026-12-12.
- [50] and [51] are model cards. The plan's note "look for an accompanying paper before citing" is answered above.
