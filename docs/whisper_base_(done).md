# Candidate Spec: Whisper-base

## 1. Identity
- **Candidate Folder Name:** `whisper_base`
- **Survey Output Path:** `/home/dangnam/voice2text/survey/whisper_base/`
- **Pretrained Model ID:** `openai/whisper-base`
- **Architecture:** Encoder-Decoder Transformer (Multilingual Whisper base)
- **Parameters:** ~74M
- **Language Prompt:** Force `language="vi"`, `task="transcribe"` via `configs/dummy_infer.yaml`.

## 2. Size & Runtime Profile
- **Estimated Weight Size:** ~295 MB (`FP32`) / ~148 MB (`FP16`/`BF16`) / ~75 MB (`INT8`)
- **Input Spec:** `16000 Hz` mono WAV -> 80-bin Log-Mel Spectrogram (native 30s window)
- **Expected CPU RTF:** ~0.25–0.45 (watch `RTF < 0.30` limit closely on CPU!)
- **ONNX Export Layout:** `encoder_model.onnx` + `decoder_model_merged.onnx`

## 3. Vietnamese Behavior (Expected)
- **Diacritics (`ă, â, đ, á, à...`):** Moderate zero-shot (better than `whisper-tiny`); strong after Vietnamese fine-tuning.
- **Native Punctuation (`. , ? !`):** **Yes (native)** — outputs punctuation and casing directly.
- **Known Watch-Outs:** Exceeds `< 50 MB` even in INT8 (~75 MB); CPU RTF may exceed `0.30` on small CPU containers without INT8 optimization.

## 4. Dependencies for Stage 01a Dummy Infer
- Already in `requirements.txt`: `torch`, `transformers`, `onnxruntime`, `scipy`, `numpy`.
- Needs approval before install if missing: `yt-dlp`, `soundfile`, `ffmpeg` (system binary).

## 5. Stage 01a Test Focus
1. Check whether Vietnamese diacritics and punctuation beat `whisper_tiny` enough to justify 2x size.
2. Measure actual CPU RTF on `30s` and `180s–300s` clips against the `< 0.30` gate.
3. Check Peak RAM during CPU inference.
