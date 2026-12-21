# Zivie Memory Eval Suite (Open & Auditable)

This package contains the saved memory artifacts, per-question verdict trails, summary results, and local ONNX retrieval runner behind Zivie's three-part memory research series (and companion lab notes).

## Complete File Inventory (15 Memory Files + 7 Result Files)

- `manifest.json`: Complete file inventory, exact byte sizes, SHA-256 prefixes, random seed (`42`), and model metadata.
- `reproduce_local_onnx.py`: Read-only local CPU ONNX indexing, reranking, and `zivie-vibe-1` evaluator (refuses to write inside `--mem-dir`, uses relative defaults with explicit CLI flags). Supports two explicit `--vibe-mode` versions:
  - `--vibe-mode historical` (default): Reproduces the exact v1 runner math that generated the archived `frontier_novel_655k_eval.json` and `frontier_locomo_75q_eval.json` packets (verified 16/16 single-novel packets, 75/75 LoCoMo packets across 5 arms, and Master Torin `-0.1603` bit-for-bit on **`onnxruntime==1.23.2`**, `numpy`, `tokenizers`, Python 3.10, Apple Silicon CPU; note that newer ONNX Runtime releases such as `1.32.0` change INT8 dynamic-quantization GEMM rounding enough to shift cosine tiebreaks and `zivie-vibe-1` readouts, e.g., `-0.1776` vs. `-0.1603`).
  - `--vibe-mode parity`: Runs the corrected v2 Bun/PyTorch-aligned runtime math (all 9 observation components `[8 axes + valence on axis 8]`, separate speaker/target centering vectors `mu_sp`/`mu_tg`, direct `key_temp`, SiLU gate MLP, and `[obs(9), wsig(1), pred(9), err(9), is_decayed(1)]` input layout). Includes `--verify-parity <parity_reference.json> [--parity-tol 1e-4]`, which requires and asserts gate `theta`, `valence`, and all 8 axes (supporting both raw 8-float arrays and `memory_engine.py`'s clamped/3-decimal named axis dicts) and exits non-zero if any diff exceeds `--parity-tol`.

### `memories/` (15 files)
- **LoCoMo (10 synthetic, human-verified dialogues, 75 stratified QA):**
  - `locomo10_zivie_cards.json` (586 date-anchored Zivie cards + opinion signals)
  - `locomo10_mem0_facts.json` (447 Mem0-style atomic facts)
  - `locomo10_rolling_notes.json` (10 single-pass dialogue summary notes capped at ~480 words)
- **LongMemEval-S Cleaned (24 stratified head-to-head haystacks, 18 answerables + 6 traps):**
  - `longmemeval_h2h24_zivie_cards.json`
  - `longmemeval_h2h24_mem0_facts.json`
  - `longmemeval_h2h24_rolling_notes.json`
- **655K-Token Single Entity-Swapped Novel (*The Count of Monte Cristo* -> *Silvercrest*, 117 chapters, 16Q):**
  - `novel_655k_zivie_narrative_cards.json` (181 narrative cards + 90 vibe signals)
  - `novel_655k_zivie_generic_cards.json` (95 logistics-lens ablation facts)
  - `novel_655k_mem0_facts.json` (177 Mem0-style atomic facts)
  - `novel_655k_multi_compaction_6x.json` (6 sequential act compactions capped at ~480 words)
  - `novel_655k_cold_control_raw.json` (Cold reader control: 13/13 original -> 0/13 swapped)
- **1.95M-Token 3-Book Entity-Swapped Library (36Q = 30 answerables + 6 traps):**
  - `three_book_2m_zivie_cards.json` (466 Zivie cards)
  - `three_book_2m_mem0_facts.json` (553 Mem0-style atomic facts)
  - `three_book_2m_rolling_notes.json` (456-word summary note merged from three book digests)
  - `three_book_2m_cold_control_raw.json` (Cold reader control: 33/33 original -> 13/33 swapped)

### `results/` (7 files)
- `frontier_summary_all3.json`: Summary across LoCoMo 75Q, LongMemEval-S 24Q, and Single-Novel 16Q (aligned to upstream LoCoMo categories: `1=multi_hop`, `4=single_hop`).
- `frontier_ablation_no_hard_gate.json`: Rerank-only & vector-only ablation results with exact per-question retrieved token counts and averages (`750.0` novel rerank, `592.1` LongMemEval rerank, `572.7` LongMemEval vector-only) computed under the same `sum(len(c) for c in ctx) // 4` rule used by `wf_eval_frontier_all3.py`.
- `frontier_locomo_75q_eval.json`: Full 75-question LoCoMo verdicts with retrieved snippets and judge reasons.
- `frontier_longmemeval_24q_eval.json`: Full 24-question LongMemEval-S verdicts with retrieved snippets and judge reasons.
- `frontier_novel_655k_eval.json`: Full 16-question Single-Novel verdicts with retrieved snippets and judge reasons.
- `frontier_3book_2m_eval.json`: Full 36-question 3-Book Library verdicts (note: retrieved passage strings were not persisted in this file; two gold answers, `anna_karenina_00` and `anna_karenina_05`, contain the malformed swap `HCamilleh`, and excluding both yields a 25/34 tie between Rolling Notes and Zivie).
- `qwen7b_full_benchmarks.json`: Aggregate results for the open-weights `Qwen/Qwen2.5-7B-Instruct` track (LoCoMo 1,986 QA retrieval + 75Q QA, LongMemEval-S 500 QA retrieval + 60Q QA, 3-season & 10-season sports, 35Q workspace traps/decay, and 7B-writer novel).

## Local Model Bundle & Methodological Notes

- **Local ONNX bundle (58.97 MB / 56.23 MiB total across 3 model artifacts, before tokenizers/runtime):**
  - `zivie-sense-1` (`bge_v4_unified_int8.onnx`, 34.54 MB / 32.94 MiB): Frozen **MIT-licensed** `BAAI/bge-small-en-v1.5` + 2.5 MB multi-layer side head tapping layers **9, 11, and 12**.
  - `MiniLM-L6` (`minilm_l6_int8.onnx`, 23.04 MB / 21.97 MiB): Stock **Apache-2.0** `cross-encoder/ms-marco-MiniLM-L-6-v2`.
  - `zivie-vibe-1` (`titans_meta_vibe_v2.npz`, 1.39 MB shared projection/gate weights; per-workspace state is **36 KiB** persisted in FP16 / **72 KiB** live in FP32).
- **Hardware & protocol provenance documented across our articles:**
  1. **Which tracks ran local CPU ONNX vs. cloud GPU FP16 PyTorch:** LoCoMo 75Q, LongMemEval-S 24Q, Single-Novel 16Q, and the 3-season sports / 35Q workspace tracks used our quantized local CPU ONNX bundle. By contrast, the **3-book 36Q comparison** ran stock Hugging Face PyTorch FP16 `BAAI/bge-small-en-v1.5` + `MiniLM-L6` (filtered from a 4-book retrieval run, which left 4 flat-RAG chunks on `novel_07`), and the **500Q LongMemEval retrieval scan** and **10-season sports track** also ran FP16 PyTorch on a cloud GPU.
  2. **Corpus excerpts & summary-note procedures:** The 3-book library totals `1,951,401` nominal tokens (`5,290` flat RAG chunks). Book 1 writers read up to 4,200 chars/chapter (~19%) for cards/atomic facts and 2,200 chars/chapter (~10%) for the 6-act rolling note; Book 2 (*Les Misérables* -> *Greyhaven Streets*) card/fact batches covered **10.9%** of raw source characters (352,000 / 3,226,426 chars; 11.0% including inserted headers/separators) and Book 3 (*Anna Karenina* -> *Sorel Estate*) covered **17.9%** of raw source characters (352,000 / 1,965,076 chars; 18.0% including formatting). The 3-book 456-word summary note was created by compressing three per-book digests together, and LoCoMo's rolling notes summarized each dialogue in one pass rather than rewriting after every session.
  3. **Unequal writer prompts & retrieval depths:** On LoCoMo, Zivie's writer requested date-anchored cards + opinion signals (35–60 cards) and reranked 20 candidates (hybrid combined cards + transcript chunks automatically), whereas the Mem0-style writer requested 25–45 atomic facts and flat RAG returned 5 raw chunks without reranking.
  4. **Early-benchmark protocol limits:** In these recorded frontier runs, LongMemEval IDs ended in `_abs`, book IDs retained source-title prefixes (`anna_karenina_05`), the frontier judge saw system names, and LongMemEval's 24Q split took the first 3 per category after an unused shuffle. Equal-budget, blind-ID reruns with saved passages are planned follow-up work.
  5. **What is bundled vs. not hosted here:** This static archive bundles all 15 memory stores, all 7 verdict/summary logs, `manifest.json`, and `reproduce_local_onnx.py` for direct inspection and SHA-256 verification. The custom INT8 weight artifacts (`bge_v4_unified_int8.onnx`, `minilm_l6_int8.onnx`, `titans_meta_vibe_v2.npz`), tokenizer files, prepared QA split JSONs, and `parity_reference.json` are **not hosted inside this static archive** yet. Raw public datasets and base weights come from upstream `snap-research/locomo` (**CC BY-NC 4.0**), `xiaowu0162/longmemeval-cleaned` (**MIT**), Project Gutenberg (*The Count of Monte Cristo*, *Les Misérables*, *Anna Karenina*, **Public Domain**), `BAAI/bge-small-en-v1.5` (MIT), and `cross-encoder/ms-marco-MiniLM-L-6-v2` (Apache-2.0); pin `onnxruntime==1.23.2` when replaying `--vibe-mode historical`.

## Dataset Licensing Note

The evaluation runner (`reproduce_local_onnx.py`) and Zivie's code/models are licensed under **Apache-2.0**. Derived benchmark files in `benchmarks/memories/` and `benchmarks/results/` retain their upstream dataset licenses (in particular, LoCoMo-derived artifacts remain **CC BY-NC 4.0** per `snap-research/locomo`). See [NOTICE](../NOTICE) for full attributions.
