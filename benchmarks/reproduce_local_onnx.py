#!/usr/bin/env python3
"""
Zivie Reproducible Local ONNX Indexer, Reranker & zivie-vibe-1 Evaluator
========================================================================
Runs locally on CPU using Zivie's INT8 ONNX bundle (58.97 MB / 56.23 MiB total):
  - zivie-sense-1 (`bge_v4_unified_int8.onnx`, 34.54 MB / 32.94 MiB — MIT BGE-small + 2.5 MB side head)
  - MiniLM-L6 (`minilm_l6_int8.onnx`, 23.04 MB / 21.97 MiB — Apache-2.0 cross-encoder reranker)
  - zivie-vibe-1 (`titans_meta_vibe_v2.npz`, 1.39 MB shared weights; 36 KiB FP16 / 72 KiB FP32 state per workspace)

Reads the saved frontier memories from eval-suite/memories/ (strictly read-only — never mutates inputs)
and builds retrieved context packets for all systems across:
  1. 655K-Token Entity-Swapped Novel (16Q)
  2. LoCoMo (10 conversations, 75 stratified QA)
  3. LongMemEval-S Cleaned (24 stratified H2H QA)

Versioning of zivie-vibe-1 math (`--vibe-mode`):
  - `historical` (default): Reproduces the exact v1 runner math that generated the archived
    `frontier_novel_655k_eval.json` and `frontier_locomo_75q_eval.json` packets (verified 16/16
    single-novel packets, 75/75 LoCoMo packets, and Master Torin -0.1603 bit-for-bit on
    `onnxruntime==1.23.2` CPU; newer ORT releases such as 1.32.0 change INT8 GEMM rounding).
  - `parity`: Runs the corrected v2 Bun/PyTorch-aligned math (all 9 observation components
    [8 axes + valence on axis 8], separate speaker/target centering vectors `mu_sp`/`mu_tg`,
    direct `key_temp`, SiLU gate MLP, and `[obs(9), wsig(1), pred(9), err(9), is_decayed(1)]`
    gate input order). Use `--verify-parity <parity_reference.json>` to assert exact numerical
    alignment (exits non-zero if theta, valence, or 8-axis errors exceed `--parity-tol`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

VIBE_AXIS_NAMES = (
    "frustrated",
    "enthusiastic",
    "skeptical",
    "overloaded",
    "friction",
    "warm_ally",
    "craft_driven",
    "playful",
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MEM = SCRIPT_DIR / "memories"
DEFAULT_DATA = SCRIPT_DIR / "data"
DEFAULT_ONNX = SCRIPT_DIR / "models" / "onnx"
DEFAULT_NPZ = SCRIPT_DIR / "models" / "titans_meta_vibe_v2.npz"
DEFAULT_OUT = SCRIPT_DIR / "out" / "retrieved_contexts_all3.json"


class LocalZivieStack:
    def __init__(self, onnx_dir: Path, npz_path: Path, vibe_mode: str = "historical") -> None:
        if vibe_mode not in ("historical", "parity"):
            raise ValueError(f"Unsupported vibe_mode={vibe_mode!r}; expected 'historical' or 'parity'.")
        self.vibe_mode = vibe_mode

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4

        self.bge_tok = Tokenizer.from_file(str(onnx_dir / "bge_v4_tokenizer/tokenizer.json"))
        self.bge_tok.enable_truncation(max_length=160)
        self.bge_tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.bge_sess = ort.InferenceSession(str(onnx_dir / "bge_v4_unified_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

        self.ce_tok = Tokenizer.from_file(str(onnx_dir / "minilm_l6_tokenizer/tokenizer.json"))
        self.ce_tok.enable_truncation(max_length=384)
        self.ce_tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.ce_sess = ort.InferenceSession(str(onnx_dir / "minilm_l6_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.ce_in_names = {i.name for i in self.ce_sess.get_inputs()}

        z = np.load(str(npz_path))
        self.R_s = z["R_s"].astype(np.float32)
        self.R_t = z["R_t"].astype(np.float32)
        self.W_exp = z["W_exp"].astype(np.float32)
        raw_kt = float(z["key_temp"][0])
        self.key_temp = float(np.log1p(np.exp(raw_kt))) if vibe_mode == "historical" else raw_kt
        self.g_w1_w, self.g_w1_b = z["g_w1_w"].astype(np.float32), z["g_w1_b"].astype(np.float32)
        self.g_w2_w, self.g_w2_b = z["g_w2_w"].astype(np.float32), z["g_w2_b"].astype(np.float32)
        self.mom_scale = float(z["mom_scale"][0])
        self.n_slots = self.W_exp.shape[0]
        self.d_emb = self.R_s.shape[1]
        self._ent_cache: dict[str, np.ndarray] = {}
        self._raw_ent_cache: dict[str, np.ndarray] = {}
        self.mu_sp: np.ndarray | None = None
        self.mu_tg: np.ndarray | None = None
        self.reset_holo()

    def set_centering(self, mu_sp: np.ndarray | None, mu_tg: np.ndarray | None) -> None:
        self.mu_sp = None if mu_sp is None else np.asarray(mu_sp, dtype=np.float32)
        self.mu_tg = None if mu_tg is None else np.asarray(mu_tg, dtype=np.float32)

    def encode_all(
        self, texts: list[str], batch_size: int = 32, label: str = ""
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(texts)
        if not n:
            return (
                np.zeros((0, 384), np.float32),
                np.zeros((0,), np.float32),
                np.zeros((0,), np.float32),
                np.zeros((0, 8), np.float32),
            )
        # Length-sort batches so short cards never pay padding overhead of long chunks
        order = sorted(range(n), key=lambda i: len(texts[i]))
        embs = np.zeros((n, 384), dtype=np.float32)
        vals = np.zeros((n,), dtype=np.float32)
        wsigs = np.zeros((n,), dtype=np.float32)
        axes8 = np.zeros((n, 8), dtype=np.float32)
        t0 = time.time()
        for i in range(0, n, batch_size):
            idxs = order[i : i + batch_size]
            chunk = [texts[k] if (texts[k] and texts[k].strip()) else " " for k in idxs]
            encs = self.bge_tok.encode_batch(chunk)
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            outs = self.bge_sess.run(None, {"input_ids": ids, "attention_mask": mask})
            e = outs[0].astype(np.float32)
            e /= (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
            v = outs[2].reshape(-1).astype(np.float32)
            w = outs[3].reshape(-1).astype(np.float32)
            ax = outs[4].reshape(-1, 8).astype(np.float32) if len(outs) > 4 else np.zeros((len(idxs), 8), dtype=np.float32)
            for pos, orig_i in enumerate(idxs):
                embs[orig_i] = e[pos]
                vals[orig_i] = v[pos]
                wsigs[orig_i] = w[pos]
                axes8[orig_i] = ax[pos]
            if label and ((i + batch_size) % 320 == 0 or i + batch_size >= n):
                print(f"  [{label}] encoded {min(i + batch_size, n)}/{n} ({time.time() - t0:.1f}s)", flush=True)
        return embs, vals, wsigs, axes8

    def embed(self, texts: list[str], batch_size: int = 32, label: str = "") -> np.ndarray:
        return self.encode_all(texts, batch_size=batch_size, label=label)[0]

    def rerank(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros((0,), np.float32)
        pairs = [(query, d if (d and d.strip()) else " ") for d in docs]
        encs = self.ce_tok.encode_batch(pairs)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed: dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.ce_in_names:
            feed["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
        logits = self.ce_sess.run(None, feed)[0]
        return logits.reshape(-1).astype(np.float32)

    def reset_holo(self) -> None:
        self.M = np.zeros((self.n_slots, 9), dtype=np.float32)
        self.S = np.zeros((self.n_slots, 9), dtype=np.float32)

    def _raw_ent_emb(self, s: str) -> np.ndarray:
        k = s.lower().strip()
        if k not in self._raw_ent_cache:
            self._raw_ent_cache[k] = self.embed([s])[0]
        return self._raw_ent_cache[k]

    def _ent_emb_historical(self, s: str) -> np.ndarray:
        k = s.lower().strip()
        if k not in self._ent_cache:
            e = self._raw_ent_emb(s)
            e = e - e.mean()
            self._ent_cache[k] = e / (np.linalg.norm(e) + 1e-8)
        return self._ent_cache[k]

    def _asm_from_vecs(self, e_sp: np.ndarray, e_tg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.vibe_mode == "parity":
            sp = e_sp - self.mu_sp if self.mu_sp is not None else e_sp
            tg = e_tg - self.mu_tg if self.mu_tg is not None else e_tg
            sp = sp / (np.linalg.norm(sp) + 1e-9)
            tg = tg / (np.linalg.norm(tg) + 1e-9)
        else:
            sp, tg = e_sp, e_tg
        kb = (sp @ self.R_s.T) * (tg @ self.R_t.T)
        kb = kb / (np.linalg.norm(kb) + 1e-8)
        logits = (self.W_exp @ kb) * self.key_temp
        top_i = np.argpartition(logits, -12)[-12:]
        tv = logits[top_i] - logits[top_i].max()
        p = np.exp(tv)
        return top_i, (p / (p.sum() + 1e-9)).astype(np.float32)

    def _asm(self, sp: str, tg: str) -> tuple[np.ndarray, np.ndarray]:
        if self.vibe_mode == "parity":
            return self._asm_from_vecs(self._raw_ent_emb(sp), self._raw_ent_emb(tg))
        return self._asm_from_vecs(self._ent_emb_historical(sp), self._ent_emb_historical(tg))

    def imprint_vecs(
        self, e_sp: np.ndarray, e_tg: np.ndarray, y9: np.ndarray, wsig: float, is_decayed: float = 1.0
    ) -> float:
        """Exact Bun/PyTorch parity update taking pre-computed speaker/target vectors and 9-axis observation."""
        if wsig < 0.25:
            return 0.0
        top_i, probs = self._asm_from_vecs(e_sp, e_tg)
        pred = probs @ self.M[top_i]
        obs = np.asarray(y9, dtype=np.float32)
        err = obs - pred
        feat = np.concatenate([obs, np.array([wsig], dtype=np.float32), pred, err, np.array([is_decayed], dtype=np.float32)])
        z1 = self.g_w1_w @ feat + self.g_w1_b
        h = z1 / (1.0 + np.exp(-np.clip(z1, -30.0, 30.0)))
        g_raw = self.g_w2_w @ h + self.g_w2_b
        sig = 1.0 / (1.0 + np.exp(-np.clip(g_raw, -30.0, 30.0)))
        theta, alpha, eta = float(sig[0]), 0.55 * float(sig[1]), 0.85 * float(sig[2])
        p_sq = float(np.sum(probs * probs)) + 1e-6
        for j, slot in enumerate(top_i):
            delta = (float(probs[j]) / p_sq) * theta * err
            self.S[slot] = eta * self.S[slot] + 0.35 * delta
            self.M[slot] = np.clip((1.0 - alpha * float(probs[j])) * self.M[slot] + delta + self.mom_scale * self.S[slot], -1.5, 1.5)
        return theta

    def read_vecs(self, e_sp: np.ndarray, e_tg: np.ndarray) -> tuple[float, np.ndarray]:
        top_i, probs = self._asm_from_vecs(e_sp, e_tg)
        out = np.tanh(probs @ self.M[top_i])
        return float(out[8]), out[:8]

    def imprint(
        self,
        sp: str,
        tg: str,
        val: float,
        wsig: float,
        axes8: np.ndarray | None = None,
        is_decayed: float = 1.0,
    ) -> float:
        if wsig < 0.25:
            return self.read_vibe(sp, tg)
        if self.vibe_mode == "parity":
            y9 = np.zeros(9, dtype=np.float32)
            if axes8 is not None:
                y9[:8] = np.asarray(axes8, dtype=np.float32)
            y9[8] = float(np.clip(val, -1.0, 1.0))
            self.imprint_vecs(self._raw_ent_emb(sp), self._raw_ent_emb(tg), y9, wsig, is_decayed=is_decayed)
            return self.read_vibe(sp, tg)

        # Historical v1 archived replay math (reproduces archived single-novel & LoCoMo packets bit-for-bit)
        top_i, probs = self._asm(sp, tg)
        pred = probs @ self.M[top_i]
        obs = np.zeros(9, dtype=np.float32)
        obs[0] = float(np.clip(val, -1.0, 1.0))
        err = obs - pred
        feat = np.concatenate([pred, obs, err, np.array([wsig, float(np.linalg.norm(err))], dtype=np.float32)])
        h = np.maximum(0.0, self.g_w1_w @ feat + self.g_w1_b)
        sig = 1.0 / (1.0 + np.exp(-np.clip(self.g_w2_w @ h + self.g_w2_b, -20.0, 20.0)))
        theta, alpha, eta = float(sig[0]) * 0.65, float(sig[1]) * 0.12, float(sig[2]) * 0.85
        p_sq = float(np.sum(probs * probs)) + 1e-6
        for j, slot in enumerate(top_i):
            delta = (float(probs[j]) / p_sq) * theta * err
            self.S[slot] = eta * self.S[slot] + 0.35 * delta
            self.M[slot] = np.clip((1.0 - alpha * float(probs[j])) * self.M[slot] + delta + self.mom_scale * self.S[slot], -1.5, 1.5)
        return self.read_vibe(sp, tg)

    def read_vibe(self, sp: str, tg: str) -> float:
        top_i, probs = self._asm(sp, tg)
        axis = 8 if self.vibe_mode == "parity" else 0
        return float(math.tanh(float(probs @ self.M[top_i, axis])))


def verify_parity_fixture(stack: LocalZivieStack, fixture_path: Path, tol: float = 1e-4) -> dict[str, Any]:
    """Verify exact numerical parity against parity_reference.json (shared with Bun JS & PyTorch).

    Checks gate theta, valence (axis 8), and all 8 auxiliary axes on every entry of `py_reads`:
      - Raw 8-float list/tuple `axes`: compares raw unrounded `valence` and `axes` directly to `tol`.
      - Named dict `axes` (emitted by `memory_engine.py`'s `read_holo_vibe`, which clamps negative
        axes with `max(0.0, pv[i])` and rounds `valence` and each axis to 3 decimals): applies that
        exact clamp + 3-decimal rounding before comparing to `tol`.
    Exits non-zero if `py_reads` is empty, any entry omits `axes`, or any difference exceeds `tol`.
    """
    if stack.vibe_mode != "parity":
        raise ValueError("Parity verification requires --vibe-mode parity.")
    ref = json.loads(fixture_path.read_text(encoding="utf-8"))
    steps = ref.get("steps") or []
    reads = ref.get("py_reads") or []
    if not steps:
        raise SystemExit("PARITY FAILED: fixture contains no 'steps' entries.")
    if not reads:
        raise SystemExit("PARITY FAILED: fixture contains no 'py_reads' entries.")

    stack.reset_holo()
    stack.set_centering(np.array(ref["mu_sp"], dtype=np.float32), np.array(ref["mu_tg"], dtype=np.float32))
    sp_embs = [np.array(a, dtype=np.float32) for a in ref["sp_embs"]]
    tg_embs = [np.array(a, dtype=np.float32) for a in ref["tg_embs"]]

    max_theta_diff = 0.0
    for idx_s, st in enumerate(steps):
        th = stack.imprint_vecs(sp_embs[st["si"]], tg_embs[st["ti"]], np.array(st["y9"], dtype=np.float32), float(st["write_sig"]), 1.0)
        ref_th = float(st["py_theta"])
        if not (math.isfinite(th) and math.isfinite(ref_th)):
            raise SystemExit(f"PARITY FAILED: non-finite theta at steps[{idx_s}] (pred={th}, ref={ref_th}).")
        max_theta_diff = max(max_theta_diff, abs(th - ref_th))

    max_val_diff = 0.0
    max_axes_diff = 0.0
    axes_checked = 0
    for idx_r, pr in enumerate(reads):
        val, axes8 = stack.read_vecs(sp_embs[pr["si"]], tg_embs[pr["ti"]])
        if "axes" not in pr or pr["axes"] is None:
            raise SystemExit(f"PARITY FAILED: py_reads[{idx_r}] is missing required 'axes' field.")
        ref_axes = pr["axes"]
        ref_val = float(pr["valence"])
        if not (math.isfinite(val) and math.isfinite(ref_val)):
            raise SystemExit(f"PARITY FAILED: non-finite valence at py_reads[{idx_r}] (pred={val}, ref={ref_val}).")

        if isinstance(ref_axes, dict):
            missing = [k for k in VIBE_AXIS_NAMES if k not in ref_axes]
            if missing:
                raise SystemExit(f"PARITY FAILED: py_reads[{idx_r}].axes missing keys {missing}.")
            pred_val = round(float(val), 3)
            pred_axes = np.array([round(float(max(0.0, axes8[i])), 3) for i in range(8)], dtype=np.float32)
            ref_arr = np.array([float(ref_axes[k]) for k in VIBE_AXIS_NAMES], dtype=np.float32)
        else:
            ref_arr = np.asarray(ref_axes, dtype=np.float32)
            if ref_arr.shape != (8,):
                raise SystemExit(f"PARITY FAILED: py_reads[{idx_r}].axes expected shape (8,), got {ref_arr.shape}.")
            pred_val = float(val)
            pred_axes = axes8

        if not (np.all(np.isfinite(pred_axes)) and np.all(np.isfinite(ref_arr))):
            raise SystemExit(f"PARITY FAILED: non-finite axis value at py_reads[{idx_r}].")

        val_diff = abs(pred_val - ref_val)
        axes_diff = float(np.max(np.abs(pred_axes - ref_arr)))
        max_val_diff = max(max_val_diff, val_diff)
        max_axes_diff = max(max_axes_diff, axes_diff)
        axes_checked += 1

    res = {
        "max_abs_diff_theta": max_theta_diff,
        "max_abs_diff_valence": max_val_diff,
        "max_abs_diff_axes": max_axes_diff,
        "axes_checked": axes_checked,
        "tol": tol,
    }
    print(
        f"[PARITY CHECK] max_abs_diff_theta={max_theta_diff:.3e} | "
        f"max_abs_diff_valence={max_val_diff:.3e} | "
        f"max_abs_diff_axes={max_axes_diff:.3e} (checked={axes_checked}, tol={tol:.1e})",
        flush=True,
    )
    if max_theta_diff > tol or max_val_diff > tol or max_axes_diff > tol:
        raise SystemExit(
            f"PARITY FAILED (tol={tol:.1e}): theta={max_theta_diff:.3e}, "
            f"valence={max_val_diff:.3e}, axes={max_axes_diff:.3e}"
        )
    return res


def _is_inside_dir(target: Path, protected: Path) -> bool:
    """Case-insensitive & symlink-aware containment check (safe on macOS APFS/HFS+ and POSIX)."""
    tgt = target.resolve()
    prot = protected.resolve()
    if prot.exists():
        for anc in (tgt, *tgt.parents):
            if anc.exists():
                try:
                    if os.path.samefile(anc, prot):
                        return True
                except OSError:
                    pass
    tgt_nc = os.path.normcase(str(tgt))
    prot_nc = os.path.normcase(str(prot)).rstrip(os.sep)
    return tgt_nc == prot_nc or tgt_nc.startswith(prot_nc + os.sep)


def zivie_retrieve(
    stack: LocalZivieStack,
    query: str,
    docs: list[str],
    embs: np.ndarray,
    top_k: int = 6,
    cand_k: int = 20,
    ce_gate: float = -2.5,
) -> tuple[list[str], float]:
    if not docs or len(embs) == 0:
        return [], -10.0
    qe = stack.embed([query])[0]
    sims = embs @ qe
    cands_idx = [int(i) for i in np.argsort(-sims)[: min(cand_k, len(docs))]]
    cands = [docs[i] for i in cands_idx]
    ce = stack.rerank(query, cands)
    ord_ = np.argsort(-ce)
    top_ce = float(ce[ord_[0]])
    if top_ce < ce_gate:
        return [], top_ce
    return [cands[int(j)] for j in ord_[:top_k]], top_ce


def vec_retrieve(stack: LocalZivieStack, query: str, docs: list[str], embs: np.ndarray, top_k: int = 6) -> list[str]:
    if not docs or len(embs) == 0:
        return []
    qe = stack.embed([query])[0]
    top = np.argsort(-(embs @ qe))[: min(top_k, len(docs))]
    return [docs[int(i)] for i in top]


def _configure_entity_centering(stack: LocalZivieStack, speakers: list[str], targets: list[str]) -> None:
    if stack.vibe_mode != "parity":
        stack.set_centering(None, None)
        return
    u_sp = sorted({s.strip() for s in speakers if s and s.strip()})
    u_tg = sorted({t.strip() for t in targets if t and t.strip()})
    mu_sp = np.mean([stack._raw_ent_emb(s) for s in u_sp], axis=0) if len(u_sp) >= 2 else None
    mu_tg = np.mean([stack._raw_ent_emb(t) for t in u_tg], axis=0) if len(u_tg) >= 2 else None
    stack.set_centering(mu_sp, mu_tg)


def run_novel(stack: LocalZivieStack, data_dir: Path, mem_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    novel_meta = json.loads((data_dir / "novel_qa.json").read_text(encoding="utf-8"))
    book_swapped = (data_dir / "monte_cristo_swapped.txt").read_text(encoding="utf-8")

    # Flat RAG raw chunks (1,600 chars)
    rag_chunks = [book_swapped[i : i + 1600] for i in range(0, len(book_swapped), 1600)]
    rag_embs = stack.embed([c[:750] for c in rag_chunks], label="Novel Raw RAG")

    # Load Frontier memories (read-only)
    z_nar = json.loads((mem_dir / "novel_655k_zivie_narrative_cards.json").read_text(encoding="utf-8"))
    z_gen = json.loads((mem_dir / "novel_655k_zivie_generic_cards.json").read_text(encoding="utf-8"))
    m0 = json.loads((mem_dir / "novel_655k_mem0_facts.json").read_text(encoding="utf-8"))
    mc = json.loads((mem_dir / "novel_655k_multi_compaction_6x.json").read_text(encoding="utf-8"))

    # 36 KiB zivie-vibe-1 imprinting from frontier-extracted vibe_signals
    stack.reset_holo()
    vibe_sigs = z_nar.get("vibe_signals", [])
    vibe_texts = [f"{v['speaker']} toward {v['target']}: {v['event']}" for v in vibe_sigs]
    canon_events: list[tuple[str, str, dict[str, Any]]] = []
    for v in vibe_sigs:
        sp = "Corin Halstead" if any(k in v["speaker"].lower() for k in ("corin", "halstead", "silvercrest")) else v["speaker"]
        tg = v["target"]
        for canon, aliases in [
            ("Master Torin", ("torin",)),
            ("Garrick Vale", ("garrick", "vale", "blackridge")),
            ("Selwyn", ("selwyn",)),
            ("Bramwell", ("bramwell",)),
            ("Aldric", ("aldric",)),
            ("Seraphina", ("seraphina",)),
            ("Lyra", ("lyra",)),
        ]:
            if any(a in tg.lower() for a in aliases):
                tg = canon
                break
        canon_events.append((sp, tg, v))

    tracked = ["Master Torin", "Garrick Vale", "Selwyn", "Bramwell", "Aldric", "Seraphina", "Lyra"]
    _configure_entity_centering(stack, [sp for sp, _, _ in canon_events] + ["Corin Halstead"], [tg for _, tg, _ in canon_events] + tracked)

    imprint_log = []
    if vibe_texts:
        _, vals, wsigs, axes8 = stack.encode_all(vibe_texts)
        for (sp, tg, v), val, wsig, ax in zip(canon_events, vals, wsigs, axes8):
            after = stack.imprint(sp, tg, float(val), float(wsig), axes8=ax)
            imprint_log.append({"speaker": sp, "target": tg, "val": round(float(val), 3), "wsig": round(float(wsig), 3), "after": round(after, 3), "event": v["event"][:110]})

    vibe_reads = {t: round(stack.read_vibe("Corin Halstead", t), 4) for t in tracked}

    nar_docs = [f"[{c['chapter_ref']}] {c['fact']}" for c in z_nar["cards"]]
    for tname, sc in vibe_reads.items():
        if abs(sc) >= 0.04:
            tone = "strongly positive / grateful / loyal" if sc > 0.15 else ("positive / warm" if sc > 0 else ("strongly negative / bitter vengeance" if sc < -0.15 else "negative / hostile"))
            nar_docs.append(f"[36 KB Titans v2 Relationship Vibe] Corin Halstead -> {tname}: {sc:+.2f} ({tone}).")

    gen_docs = list(z_gen.get("facts", []))
    m0_docs = list(m0.get("facts", []))
    mc_summary = mc.get("final_summary", "")

    nar_embs = stack.embed(nar_docs)
    gen_embs = stack.embed(gen_docs)
    m0_embs = stack.embed(m0_docs)

    packets = []
    for qa in novel_meta["qa"]:
        q = qa["q"]
        f_ctx = vec_retrieve(stack, q, [c[:900] for c in rag_chunks], rag_embs, top_k=5)
        m_ctx = vec_retrieve(stack, q, m0_docs, m0_embs, top_k=6)
        g_ctx, g_ce = zivie_retrieve(stack, q, gen_docs, gen_embs, top_k=6, ce_gate=-1.0)
        z_ctx, z_ce = zivie_retrieve(stack, q, nar_docs, nar_embs, top_k=6, ce_gate=-1.0)
        packets.append({
            **qa,
            "contexts": {
                "flat_rag": f_ctx,
                "multi_compaction_6x": [mc_summary],
                "mem0_frontier": m_ctx,
                "zivie_generic_lens": g_ctx,
                "zivie_narrative_lens": z_ctx,
            },
            "meta": {"zivie_top_ce": round(z_ce, 3), "generic_top_ce": round(g_ce, 3)},
        })

    print(f"[NOVEL ONNX ({stack.vibe_mode})] {len(packets)}Q indexed in {time.time()-t0:.1f}s | vibes={vibe_reads}", flush=True)
    return {
        "vibe_mode": stack.vibe_mode,
        "counts": {"flat_rag_chunks": len(rag_chunks), "mem0_facts": len(m0_docs), "zivie_generic_cards": len(gen_docs), "zivie_narrative_cards": len(nar_docs)},
        "titans_v2_36kb_vibes": vibe_reads,
        "packets": packets,
    }


def run_locomo(stack: LocalZivieStack, data_dir: Path, mem_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    loc_raw = json.loads((data_dir / "locomo10.json").read_text(encoding="utf-8"))
    loc_meta = json.loads((data_dir / "locomo_qa_75.json").read_text(encoding="utf-8"))
    z_all = json.loads((mem_dir / "locomo10_zivie_cards.json").read_text(encoding="utf-8"))["conversations"]
    m_all = json.loads((mem_dir / "locomo10_mem0_facts.json").read_text(encoding="utf-8"))["conversations"]
    n_all = json.loads((mem_dir / "locomo10_rolling_notes.json").read_text(encoding="utf-8"))["conversations"]

    conv_idx_store: dict[int, dict[str, Any]] = {}
    for ci, item in enumerate(loc_raw):
        conv = item["conversation"]
        snums = sorted(int(k.split("_")[1]) for k in conv if re.fullmatch(r"session_\d+", k))
        raw_chunks = []
        for sn in snums:
            sdate = conv.get(f"session_{sn}_date_time", f"Session {sn}")
            turns = conv[f"session_{sn}"]
            for ti in range(0, len(turns), 4):
                grp = turns[ti : ti + 4]
                body = " | ".join(f"{t.get('speaker','')}: {t.get('text','')}" for t in grp)
                raw_chunks.append(f"[{sdate}] {body}")

        z_entry = z_all[str(ci)]
        z_cards = [f"[{c['date']}] ({c['speaker']}) {c['fact']}" for c in z_entry.get("cards", [])]
        stack.reset_holo()
        vs = z_entry.get("vibe_signals", [])
        if vs:
            _configure_entity_centering(stack, [v["speaker"] for v in vs], [v["target"] for v in vs])
            _, vals, wsigs, axes8 = stack.encode_all([f"{v['speaker']} toward {v['target']}: {v['event']}" for v in vs])
            seen_pairs = set()
            for v, val, wsig, ax in zip(vs, vals, wsigs, axes8):
                stack.imprint(v["speaker"], v["target"], float(val), float(wsig), axes8=ax)
                seen_pairs.add((v["speaker"], v["target"]))
            for sp, tg in sorted(seen_pairs):
                sc = stack.read_vibe(sp, tg)
                if abs(sc) >= 0.08:
                    tone = "positive" if sc > 0 else "negative"
                    z_cards.append(f"[36 KB Vibe] {sp} -> {tg}: {sc:+.2f} ({tone}).")

        m_facts = list(m_all[str(ci)])
        conv_idx_store[ci] = {
            "raw_docs": raw_chunks, "raw_embs": stack.embed(raw_chunks),
            "z_docs": z_cards, "z_embs": stack.embed(z_cards),
            "m_docs": m_facts, "m_embs": stack.embed(m_facts),
            "notes": n_all[str(ci)],
        }

    packets = []
    for qa in loc_meta["qa_75"]:
        ci = qa["conv_idx"]
        st = conv_idx_store[ci]
        q = qa["q"]
        f_ctx = vec_retrieve(stack, q, st["raw_docs"], st["raw_embs"], top_k=5)
        m_ctx = vec_retrieve(stack, q, st["m_docs"], st["m_embs"], top_k=6)
        z_ctx, z_ce = zivie_retrieve(stack, q, st["z_docs"], st["z_embs"], top_k=6, ce_gate=-2.0)
        hyb_docs = st["z_docs"] + st["raw_docs"]
        hyb_embs = np.vstack([st["z_embs"], st["raw_embs"]]) if len(st["z_embs"]) else st["raw_embs"]
        zh_ctx, zh_ce = zivie_retrieve(stack, q, hyb_docs, hyb_embs, top_k=6, ce_gate=-2.0)
        packets.append({
            **qa,
            "contexts": {
                "flat_rag": f_ctx,
                "rolling_notes": [st["notes"]],
                "mem0_frontier": m_ctx,
                "zivie_frontier_cards": z_ctx,
                "zivie_frontier_hybrid": zh_ctx,
            },
            "meta": {"zivie_cards_ce": round(z_ce, 3), "zivie_hybrid_ce": round(zh_ce, 3)},
        })

    print(f"[LOCOMO ONNX ({stack.vibe_mode})] 75Q across 10 convs indexed in {time.time()-t0:.1f}s", flush=True)
    return {
        "vibe_mode": stack.vibe_mode,
        "counts": {
            "total_raw_chunks": sum(len(v["raw_docs"]) for v in conv_idx_store.values()),
            "total_zivie_cards": sum(len(v["z_docs"]) for v in conv_idx_store.values()),
            "total_mem0_facts": sum(len(v["m_docs"]) for v in conv_idx_store.values()),
        },
        "packets": packets,
    }


def run_longmemeval(stack: LocalZivieStack, data_dir: Path, mem_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    lme_raw = json.loads((data_dir / "longmemeval_s_cleaned.json").read_text(encoding="utf-8"))
    lme_by_id = {str(it["question_id"]): it for it in lme_raw}
    lme_meta = json.loads((data_dir / "lme_qa_24.json").read_text(encoding="utf-8"))["qa_24"]

    z_all = json.loads((mem_dir / "longmemeval_h2h24_zivie_cards.json").read_text(encoding="utf-8"))["haystacks"]
    m_all = json.loads((mem_dir / "longmemeval_h2h24_mem0_facts.json").read_text(encoding="utf-8"))["haystacks"]
    n_all = json.loads((mem_dir / "longmemeval_h2h24_rolling_notes.json").read_text(encoding="utf-8"))["haystacks"]

    packets = []
    tot_raw, tot_z, tot_m = 0, 0, 0
    for qa in lme_meta:
        qid = qa["question_id"]
        q = qa["q"]
        it = lme_by_id[qid]
        raw_chunks = []
        for sdate, sess in zip(it["haystack_dates"], it["haystack_sessions"]):
            for ti in range(0, len(sess), 6):
                grp = sess[ti : ti + 6]
                body = " | ".join(f"{m.get('role','')}: {m.get('content','')[:260]}" for m in grp)
                raw_chunks.append(f"[{sdate}] {body}")
        z_cards = [f"[{c['date']}] ({c['category']}) {c['fact']}" for c in z_all[qid].get("cards", [])]
        m_facts = list(m_all[qid])
        tot_raw += len(raw_chunks); tot_z += len(z_cards); tot_m += len(m_facts)

        raw_embs = stack.embed(raw_chunks, label=f"LME #{qa['idx']:02d}" if qa["idx"] % 6 == 0 else "")
        z_embs = stack.embed(z_cards)
        m_embs = stack.embed(m_facts)

        f_ctx = vec_retrieve(stack, q, raw_chunks, raw_embs, top_k=5)
        m_ctx = vec_retrieve(stack, q, m_facts, m_embs, top_k=6)
        z_ctx, z_ce = zivie_retrieve(stack, q, z_cards, z_embs, top_k=6, ce_gate=-2.5)
        hyb_docs = z_cards + raw_chunks
        hyb_embs = np.vstack([z_embs, raw_embs]) if len(z_embs) else raw_embs
        zh_ctx, zh_ce = zivie_retrieve(stack, q, hyb_docs, hyb_embs, top_k=6, ce_gate=-2.5)

        packets.append({
            **qa,
            "contexts": {
                "flat_rag": f_ctx,
                "rolling_notes": [n_all[qid]],
                "mem0_frontier": m_ctx,
                "zivie_frontier_cards": z_ctx,
                "zivie_frontier_hybrid": zh_ctx,
            },
            "meta": {"zivie_cards_ce": round(z_ce, 3), "zivie_hybrid_ce": round(zh_ce, 3)},
        })

    print(f"[LONGMEMEVAL ONNX] 24Q indexed in {time.time()-t0:.1f}s", flush=True)
    return {
        "counts": {"avg_raw_chunks": round(tot_raw / 24, 1), "avg_zivie_cards": round(tot_z / 24, 1), "avg_mem0_facts": round(tot_m / 24, 1)},
        "packets": packets,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible local ONNX indexer & zivie-vibe-1 evaluator")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA, help="Directory holding prepared QA inputs & raw source corpora")
    ap.add_argument("--mem-dir", type=Path, default=DEFAULT_MEM, help="Read-only eval-suite/memories/ directory")
    ap.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX, help="Directory with bge_v4_unified_int8.onnx, minilm_l6_int8.onnx & tokenizers")
    ap.add_argument("--npz-path", type=Path, default=DEFAULT_NPZ, help="Path to titans_meta_vibe_v2.npz")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSON path for generated retrieval packets")
    ap.add_argument("--vibe-mode", choices=("historical", "parity"), default="historical", help="'historical' reproduces archived 16/16 novel & 75/75 LoCoMo packets; 'parity' matches Bun/PyTorch 9-axis SiLU runtime")
    ap.add_argument("--verify-parity", type=Path, default=None, help="Optional parity_reference.json fixture to verify exact numerical match in --vibe-mode parity")
    ap.add_argument("--parity-tol", type=float, default=1e-4, help="Maximum allowed absolute difference for --verify-parity before exiting non-zero")
    ap.add_argument("--suites", nargs="+", choices=("novel", "locomo", "longmemeval"), default=["novel", "locomo", "longmemeval"], help="Which suites to run")
    args = ap.parse_args()

    if _is_inside_dir(args.out, args.mem_dir):
        raise SystemExit(f"Refusing to write --out ({args.out.resolve()}) inside read-only --mem-dir ({args.mem_dir.resolve()}).")

    t0 = time.time()
    stack = LocalZivieStack(args.onnx_dir, args.npz_path, vibe_mode=args.vibe_mode)
    if args.verify_parity is not None:
        verify_parity_fixture(stack, args.verify_parity, tol=args.parity_tol)
        if not args.data_dir.exists():
            return

    out: dict[str, Any] = {"vibe_mode": args.vibe_mode}
    if "novel" in args.suites:
        out["novel_655k"] = run_novel(stack, args.data_dir, args.mem_dir)
    if "locomo" in args.suites:
        out["locomo_75q"] = run_locomo(stack, args.data_dir, args.mem_dir)
    if "longmemeval" in args.suites:
        out["longmemeval_24q"] = run_longmemeval(stack, args.data_dir, args.mem_dir)
    out["elapsed_seconds"] = round(time.time() - t0, 2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE ({args.vibe_mode}) in {out['elapsed_seconds']}s -> {args.out}")


if __name__ == "__main__":
    main()
