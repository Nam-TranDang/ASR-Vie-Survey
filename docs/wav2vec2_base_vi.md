# Candidate Spec: Wav2Vec2-base-vi

## 1. Identity
- **Candidate Folder Name:** `wav2vec2_base_vi`
- **Survey Output Path:** `/home/dangnam/voice2text/survey/wav2vec2_base_vi/`
- **Pretrained Model ID:** `nguyenvulebinh/wav2vec2-base-vietnamese-250h`
- **Architecture:** Wav2Vec2 Transformer + CTC head
- **Parameters:** ~95M
- **Training Data (Pretrained):** 250 hours of Vietnamese speech

## 2. Size & Runtime Profile
- **Estimated Weight Size:** ~380 MB (`FP32`) / ~190 MB (`FP16`/`BF16`) / ~95 MB (`INT8`)
- **Input Spec:** Raw `16000 Hz` mono `float32` waveform (zero-mean, unit-variance normalized)
- **Expected CPU RTF:** ~0.20–0.40 (slower than Zipformer/Conformer on CPU)
- **ONNX Export Layout:** Single `model.onnx` + `vocab.json` (optional KenLM n-gram decoder)

## 3. Vietnamese Behavior (Expected)
- **Diacritics (`ă, â, đ, á, à...`):** Good on clean read speech; weaker on noisy YouTube/Facebook videos unless paired with a KenLM language model or fine-tuned.
- **Native Punctuation (`. , ? !`):** **No** — outputs lowercase Vietnamese text only.
- **Known Watch-Outs:** Exceeds `< 50 MB` even in INT8 (~95 MB) and trained on less data (250h) than `Zipformer-30M` (6000h) and `PhoWhisper-tiny` (844h). Treat mainly as a simple Hugging Face CTC reference baseline.

## 4. Dependencies for Stage 01a Dummy Infer
- Already in `requirements.txt`: `torch`, `transformers`, `onnxruntime`, `numpy`, `scipy`.
- Needs approval before install if missing: `yt-dlp`, `soundfile`, `ffmpeg` (system binary).

## 5. Stage 01a Test Focus
1. Run as an easy Hugging Face reference baseline for Vietnamese diacritics.
2. Compare CPU RTF and Peak RAM directly against `phowhisper_tiny` and `zipformer_30m_rnnt_vi`.
3. Confirm whether 95M size disqualifies it from v1 deployment.
