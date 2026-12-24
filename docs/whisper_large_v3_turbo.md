# Candidate Spec: Whisper-large-v3-turbo (Benchmark & Offline Teacher)

## 1. Identity
- **Candidate Folder Name:** `whisper_large_v3_turbo`
- **Survey Output Path:** `/home/dangnam/voice2text/survey/whisper_large_v3_turbo/`
- **Pretrained Model ID:** `openai/whisper-large-v3-turbo`
- **Architecture:** Encoder-Decoder Transformer (32 encoder layers, 4 decoder layers)
- **Parameters:** ~809M
- **Language Prompt:** Force `language="vi"`, `task="transcribe"` via `configs/dummy_infer.yaml`.

## 2. Size & Runtime Profile
- **Estimated Weight Size:** ~3.2 GB (`FP32`) / ~1.6 GB (`FP16`/`BF16`) / ~800 MB (`INT8`)
- **Input Spec:** `16000 Hz` mono WAV -> 80/128-bin Log-Mel Spectrogram (Whisper v3 uses 128 Mel bins; native 30s window)
- **Expected CPU RTF:** `> 1.0` (too slow for `< 0.30` CPU deploy target)
- **Expected GPU RTF (RTX 5070 Ti):** Fast (`< 0.05` in `fp16`/`bf16`)

## 3. Suitability for v1 Goal
- **v1 CPU Deploy Target:** **Not suitable.** Exceeds `< 50 MB` weight target (~16x+ over), exceeds `<= 1.5 GB` container RAM in FP16/FP32, and fails `RTF < 0.30` on CPU.
- **v1 Local GPU Role (Recommended):**
  1. **Accuracy Ceiling Benchmark:** Run on RTX 5070 Ti in Stage 01a to see best-case Vietnamese text and punctuation on your real YouTube/Facebook clips.
  2. **Offline Distillation Teacher:** Generate pseudo-labels or punctuation transfer labels for smaller v1 students (`docs/v1/distillation_technique.md`).

## 4. Dependencies for Stage 01a Dummy Infer
- Already in `requirements.txt`: `torch`, `transformers`, `scipy`, `numpy`.
- Needs approval before install if missing: `yt-dlp`, `soundfile`, `ffmpeg` (system binary).

## 5. Stage 01a Test Focus
1. Run on **GPU (`cuda`, `bf16`/`fp16`)** as an upper-bound reference for Vietnamese diacritics and native `. , ? !` punctuation.
2. Compare output quality directly against small deployable models (`gipformer_68m_rnnt`, `zipformer_30m_rnnt_vi`, `phowhisper_tiny`).
3. Evaluate suitability as an offline Teacher for `docs/v1/distillation_technique.md`.
