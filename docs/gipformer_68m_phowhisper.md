# Candidate Spec: Gipformer1.5-68M + PhoWhisper (Dual-Model Combo)

## 1. Identity
- **Candidate Folder Name:** `gipformer_68m_phowhisper`
- **Survey Output Path:** `/home/dangnam/voice2text/survey/gipformer_68m_phowhisper/`
- **Primary Model ID (Model A):** `g-group-ai-lab/gipformer1.5-68M-rnnt` (Zipformer RNN-T, ~68M)
- **Secondary Model ID (Model B):** `vinai/PhoWhisper-tiny` (~39M, default) — switchable to `vinai/PhoWhisper-base` (~74M) via YAML config
- **Architecture:** Hybrid Dual-ASR (RNN-T + Encoder-Decoder Transformer)

## 2. Size & Runtime Profile (Combined INT8)
- **Estimated Combined Size (`INT8`):** ~110–125 MB (`gipformer1.5` ~70–85 MB + `PhoWhisper-tiny` ~40 MB)
- **Input Spec:** `16000 Hz` mono WAV (shared audio input converted once in temp dir)
- **Expected CPU RTF:**
  - **2-Pass Confidence Fallback:** ~0.12–0.28 (runs PhoWhisper only on low-confidence chunks)
  - **Parallel Word-Alignment:** ~0.25–0.45 (runs both models on every chunk; watch `< 0.30` gate)

## 3. Combination Modes (Selectable in `config.yaml`)
1. **Mode 1 — Parallel Word-Alignment (ROVER / Merge):**
   - Run both `gipformer1.5-68M-rnnt` and `PhoWhisper` on the same clip.
   - Align output words; keep matching words and resolve mismatches using token confidence or Vietnamese n-gram/LM scoring.
2. **Mode 2 — 2-Pass Confidence Fallback (Faster):**
   - Run `gipformer1.5-68M-rnnt` first on all chunks.
   - Run `PhoWhisper` only on chunks where Gipformer confidence is below threshold (configured in YAML) and merge results.

## 4. Vietnamese Behavior & Trade-Offs
- **Pros:** Combines RNN-T robustness on noisy/accented speech (`gipformer1.5`) with Transformer context (`PhoWhisper`) to cut substitution and diacritic errors.
- **Watch-Outs:** Combined INT8 size (~110–125 MB) is above `< 50 MB`, and parallel CPU RTF may exceed `0.30`. Neither base model guarantees full `. , ? !` punctuation without tuning or a punctuation step.

## 5. Dependencies for Stage 01a Dummy Infer
- Already in `requirements.txt`: `torch`, `transformers`, `onnxruntime`, `numpy`, `scipy`, `editdistance`.
- Needs approval before install if missing: `sherpa-onnx`, `yt-dlp`, `soundfile`, `ffmpeg` (system binary).

## 6. Stage 01a Test Focus
1. Test **Mode 1 (Parallel Word-Alignment)** and **Mode 2 (2-Pass Confidence Fallback)** on the same YouTube/Facebook links.
2. Check how often `PhoWhisper` actually fixes `gipformer1.5` diacritics vs adds errors.
3. Measure combined CPU `RTF`, Peak RAM, and total INT8 size against single-model `gipformer_68m_rnnt`.
