# Candidate Spec: ChunkFormer / FastConformer-CTC-vi

## 1. Identity
- **Candidate Folder Name:** `chunkformer_ctc_vi`
- **Survey Output Path:** `/home/dangnam/voice2text/survey/chunkformer_ctc_vi/`
- **Pretrained Model ID:** `khanhld/chunkformer-ctc-large-vie` (or smaller Vietnamese FastConformer-CTC checkpoint if verified)
- **Architecture:** Conformer / ChunkFormer with CTC decoding (non-autoregressive)
- **Parameters:** ~15M–110M (variant-dependent; `chunkformer-ctc-large-vie` is ~110M)

## 2. Size & Runtime Profile
- **Estimated Weight Size:**
  - Small (15M–30M): ~60–120 MB (`FP32`) / ~30–60 MB (`FP16`/`BF16`) / ~20–35 MB (`INT8`)
  - Large (~110M): ~440 MB (`FP32`) / ~220 MB (`FP16`/`BF16`) / ~115 MB (`INT8`)
- **Input Spec:** `16000 Hz` mono WAV -> 80-bin Log-Mel / Fbank features
- **Expected CPU RTF:** **~0.05–0.12** (single-pass CTC)
- **ONNX Export Layout:** Single `model.onnx` + vocab/tokenizer file

## 3. Vietnamese Behavior (Expected)
- **Diacritics (`ă, â, đ, á, à...`):** Strong on large checkpoint; good on small variants.
- **Native Punctuation (`. , ? !`):** **No** — outputs plain text; needs a separate punctuation step (`docs/v1/distillation_technique.md`).
- **Known Watch-Outs:** Handles long chunks (`30s–300s`) without autoregressive hallucination loops. Large public checkpoint exceeds `< 50 MB` even in INT8; verify size-vs-accuracy trade-off.

## 4. Dependencies for Stage 01a Dummy Infer
- Already in `requirements.txt`: `torch`, `onnxruntime`, `numpy`, `scipy`.
- Needs approval before install if missing: `chunkformer` (or model repo dependencies), `yt-dlp`, `soundfile`, `ffmpeg` (system binary).

## 5. Stage 01a Test Focus
1. Check zero-shot Vietnamese diacritics on noisy social media clips (`30s–300s`).
2. Check actual checkpoint disk size and Peak RAM on CPU.
3. Measure CPU RTF and verify ONNX export feasibility.
