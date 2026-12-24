# Candidate Spec: PhoWhisper-tiny

## 1. Identity
- **Candidate Folder Name:** `phowhisper_tiny`
- **Survey Output Path:** `/home/dangnam/voice2text/survey/phowhisper_tiny/`
- **Pretrained Model ID:** `vinai/PhoWhisper-tiny`
- **Architecture:** Encoder-Decoder Transformer (Whisper tiny architecture)
- **Parameters:** ~39M
- **Training Data (Pretrained):** 844 hours of Vietnamese speech (VinAI)

## 2. Size & Runtime Profile
- **Estimated Weight Size:** ~155 MB (`FP32`) / ~78 MB (`FP16`/`BF16`) / **~40 MB (`INT8`)**
- **Input Spec:** `16000 Hz` mono WAV -> 80-bin Log-Mel Spectrogram (native 30s window)
- **Expected CPU RTF:** ~0.15–0.30 (ONNX Runtime with KV-cache)
- **ONNX Export Layout:** `encoder_model.onnx` + `decoder_model_merged.onnx`

## 3. Vietnamese Behavior (Expected)
- **Diacritics (`ă, â, đ, á, à...`):** Strong (Vietnamese-specialized).
- **Native Punctuation (`. , ? !`):** Mostly unpunctuated lowercase out of the box; needs fine-tuning or separate punctuation step (`docs/v1/distillation_technique.md`).
- **Known Watch-Outs:** Autoregressive decoder can loop/hallucinate on silence or background music. Check behavior on silent/music intros during Stage 01a dummy infer; plan Silero VAD for clips > 30s.

## 4. Dependencies for Stage 01a Dummy Infer
- Already in `requirements.txt`: `torch`, `transformers`, `onnxruntime`, `scipy`, `numpy`.
- Needs approval before install if missing: `yt-dlp`, `soundfile` (or `librosa`), `ffmpeg` (system binary).

## 5. Stage 01a Test Focus
1. Check Vietnamese tone/diacritic accuracy on clean and noisy social clips (`30s–300s`).
2. Check whether repetition loops appear on background music.
3. Measure raw PyTorch CPU & GPU RTF and note punctuation output.
