# Candidate Spec: Whisper-tiny

## 1. Identity
- **Candidate Folder Name:** `whisper_tiny`
- **Survey Output Path:** `/home/dangnam/voice2text/survey/whisper_tiny/`
- **Pretrained Model ID:** `openai/whisper-tiny`
- **Architecture:** Encoder-Decoder Transformer (Multilingual Whisper tiny)
- **Parameters:** ~39M
- **Language Prompt:** Force `language="vi"`, `task="transcribe"` via `configs/dummy_infer.yaml`.

## 2. Size & Runtime Profile
- **Estimated Weight Size:** ~155 MB (`FP32`) / ~78 MB (`FP16`/`BF16`) / **~40 MB (`INT8`)**
- **Input Spec:** `16000 Hz` mono WAV -> 80-bin Log-Mel Spectrogram (native 30s window)
- **Expected CPU RTF:** ~0.15–0.30 (ONNX Runtime with KV-cache)
- **ONNX Export Layout:** `encoder_model.onnx` + `decoder_model_merged.onnx`

## 3. Vietnamese Behavior (Expected)
- **Diacritics (`ă, â, đ, á, à...`):** Weak zero-shot on Vietnamese; typically requires Vietnamese fine-tuning (Stage 04) to reach acceptable DER/WER.
- **Native Punctuation (`. , ? !`):** **Yes (native)** — outputs punctuation and casing directly.
- **Known Watch-Outs:** High zero-shot tone/word errors on fast Vietnamese speech and regional accents; risk of hallucination during music/silence.

## 4. Dependencies for Stage 01a Dummy Infer
- Already in `requirements.txt`: `torch`, `transformers`, `onnxruntime`, `scipy`, `numpy`.
- Needs approval before install if missing: `yt-dlp`, `soundfile`, `ffmpeg` (system binary).

## 5. Stage 01a Test Focus
1. Check zero-shot Vietnamese diacritic error severity vs `phowhisper_tiny`.
2. Inspect native `. , ? !` punctuation placement quality on Vietnamese sentences.
3. Measure CPU & GPU RTF to verify baseline speed at 39M params.
