# Candidate Spec: Zipformer-30M-RNNT-vi

## 1. Identity

- **Candidate Folder Name:** `zipformer_30m_rnnt_vi`
- **Survey Output Path:** `/home/dangnam/voice2text/survey/zipformer_30m_rnnt_vi/`
- **Pretrained Model ID:** `hynt/Zipformer-30M-RNNT-6000h` (also check `sherpa-onnx` pre-exported Vietnamese Zipformer ONNX releases)
- **Architecture:** Zipformer Transducer (RNN-T)
- **Parameters:** ~30M
- **Training Data (Pretrained):** 6,000 hours of diverse Vietnamese speech

## 2. Size & Runtime Profile

- **Estimated Weight Size:** ~120 MB (`FP32`) / ~60 MB (`FP16`/`BF16`) / **~35 MB (`INT8`)**
- **Input Spec:** `16000 Hz` mono WAV -> 80-bin Fbank features
- **Expected CPU RTF:** **~0.05–0.12** (fastest CPU candidate)
- **ONNX Export Layout:** `encoder.onnx` + `decoder.onnx` + `joiner.onnx` + `tokens.txt`

## 3. Vietnamese Behavior (Expected)

- **Diacritics (`ă, â, đ, á, à...`):** **Very strong** zero-shot across accents and noisy audio (trained on 6,000h Vietnamese).
- **Native Punctuation (`. , ? !`):** **No** — outputs plain lowercase Vietnamese text. Needs a separate punctuation step or distillation (`docs/v1/distillation_technique.md`).
- **Known Watch-Outs:** Zero repetition/hallucination loops on silence/music. Fine-tuning requires `k2`/`icefall` (heavier training setup than Hugging Face `transformers`), though zero-shot quality may already meet v1 diacritics goals.

## 4. Dependencies for Stage 01a Dummy Infer

- Already in `requirements.txt`: `onnxruntime`, `numpy`, `scipy`.
- Needs approval before install if missing: `sherpa-onnx` (lightweight ONNX Runtime wrapper for Zipformer), `yt-dlp`, `soundfile`, `ffmpeg` (system binary).

## 5. Stage 01a Test Focus

1. Verify zero-shot Vietnamese diacritics (`ă, â, đ, á, à...`) on real noisy YouTube/Facebook links.
2. Measure CPU RTF and Peak RAM for both FP32 and INT8 ONNX graphs.
3. Confirm whether zero-shot ASR output is already strong enough to skip ASR fine-tuning and focus on punctuation later.
