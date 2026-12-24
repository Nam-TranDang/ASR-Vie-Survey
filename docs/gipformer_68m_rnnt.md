# Candidate Spec: Gipformer1.5-68M-RNNT

## 1. Identity
- **Candidate Folder Name:** `gipformer_68m_rnnt`
- **Survey Output Path:** `/home/dangnam/voice2text/survey/gipformer_68m_rnnt/`
- **Pretrained Model ID:** `g-group-ai-lab/gipformer1.5-68M-rnnt`
- **Architecture:** Zipformer Transducer (RNN-T, `k2` / `icefall` / `sherpa-onnx`)
- **Parameters:** ~68M
- **License:** MIT

## 2. Size & Runtime Profile
- **Estimated Weight Size:** ~270 MB (`FP32`) / ~135 MB (`FP16`/`BF16`) / **~70–85 MB (`INT8`)**
- **Pre-Exported ONNX:** Repo ships both `FP32` and `INT8` ONNX graphs (`encoder`, `decoder`, `joiner`, `tokens.txt`, `bpe.model`).
- **Input Spec:** `16000 Hz` mono WAV -> 80-bin Fbank features
- **Expected CPU RTF:** **~0.08–0.15** (fast CPU inference via `sherpa-onnx` / ONNX Runtime)

## 3. Vietnamese Behavior (Expected)
- **Diacritics (`ă, â, đ, á, à...`):** **Very strong** across North/Central/South accents, noisy audio, and mixed domain terms.
- **Native Punctuation (`. , ? !`):** **No** — outputs plain lowercase Vietnamese text. Needs a separate punctuation step or distillation (`docs/v1/distillation_technique.md`).
- **Known Watch-Outs:** Exceeds `< 50 MB` size target even in `INT8` (~70–85 MB). Fine-tuning requires `k2`/`icefall`, though zero-shot quality may already meet v1 diacritics goals.

## 4. Dependencies for Stage 01a Dummy Infer
- Already in `requirements.txt`: `onnxruntime`, `numpy`, `scipy`.
- Needs approval before install if missing: `sherpa-onnx`, `yt-dlp`, `soundfile`, `ffmpeg` (system binary).

## 5. Stage 01a Test Focus
1. Verify zero-shot Vietnamese diacritics (`ă, â, đ, á, à...`) on noisy YouTube/Facebook links vs `zipformer_30m_rnnt_vi`.
2. Measure exact ONNX `FP32` and `INT8` disk size, Peak RAM, and CPU `RTF` (`< 0.30`).
3. Check if extra accuracy justifies exceeding `< 50 MB`.
