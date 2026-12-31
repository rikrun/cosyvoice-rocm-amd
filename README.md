# CosyVoice on AMD ROCm

Make [Fun-CosyVoice 3.0](https://github.com/FunAudioLLM/CosyVoice) run on AMD GPUs
(ROCm) instead of CUDA — install script + one tokenizer patch + test harness.

Upstream is Apache-2.0. This repo does **not** vendor CosyVoice; it only ships
the adaptation. Clone upstream, apply the patch, install with the script.

## Tested hardware / software

| | |
|---|---|
| GPU | AMD Radeon RX 7700 XT (Navi 32 / gfx1102, 12 GB) |
| OS | Ubuntu 24.04, kernel 7.0.0-44-generic |
| Python | 3.12 |
| PyTorch | 2.10.0+rocm7.0 (HIP 7.0) |
| CosyVoice commit | `06becc8476ae40d1cb9afe8143e7311e650a301c` (2026-12-11) |
| Model | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` |

## Quick start

```bash
git clone https://github.com/FunAudioLLM/CosyVoice.git
bash scripts/install-cosyvoice-rocm.sh   # creates ~/voice-lab/cosyvoice-venv + downloads model
cd ~/voice-lab/CosyVoice
PYTHONPATH=. ~/voice-lab/cosyvoice-venv/bin/python ../scripts/test_cosyvoice3.py
```

If you already have a CosyVoice checkout, just apply the patch manually:

```bash
patch -p1 < patches/cosyvoice-tokenizer.patch
```

## Results on RX 7700 XT

Zero-shot cloning (prompt: `asset/zero_shot_prompt.wav`), verified by
back-transcribing the output with whisper.cpp (Vulkan):

| | Chinese | English |
|---|---|---|
| Audio out | 13.4 s | 11.4 s |
| Wall time | 33.8 s | 28.8 s |
| RTF | **2.52** | **2.51** |
| Back-transcription | character-perfect | character-perfect |

For reference, Qwen3-TTS 1.7B on the same card measured RTF ≈ 10 (10× slower
than realtime), so CosyVoice 3 0.5B is ~4× faster here. GPU memory at load:
~3.4 GB.

## What had to be adapted

The upstream `requirements.txt` is CUDA-only (`torch==2.3.1`, TensorRT,
deepspeed, `onnxruntime-gpu`). The install script therefore:

1. Installs ROCm torch/torchaudio 2.10.0 first, then a filtered requirement
   set (drops TensorRT/deepspeed/onnxruntime-gpu, adds CPU `onnxruntime`).
2. Fixes pins that have no Python 3.12 wheels or conflict:
   `grpcio` 1.57.0 → 1.68.1, `protobuf==4.25` → `>=4.25,<6`,
   `numpy` relaxed to `<3`, `openai-whisper` built from sdist with
   `setuptools<81` (frontend hard-imports it).
3. Repairs the `triton` package: `openai-whisper` pulls CUDA `triton 2.3.1`,
   whose uninstall deletes files shared with `triton-rocm`; force-reinstall
   `triton-rocm==3.6.0` afterwards.
4. Installs CPU `torchcodec 0.10.0` (torchaudio 2.10 `load()` requires it;
   there is no ROCm wheel).
5. Downloads the model via **ModelScope** (HuggingFace was unreachable from
   the test host).

### The one code patch: `patches/cosyvoice-tokenizer.patch`

`CosyVoice3Tokenizer` crashed inference on this stack:

```
AssertionError: < |endofprompt|> not detected in CosyVoice3 text or prompt_text
...
RuntimeError: Calculated padded input size per channel: (3). Kernel size: (4)
```

Root causes, all in tokenization of `< |endofprompt|>`:

- `add_special_tokens()` does not register in-text splitting for the fast
  tokenizer; batch `add_tokens()` containing already-existing tokens also
  fails to split.
- The registered special-token strings have **no spaces**
  (`< |endofprompt|>`), while example texts use the spaced form
  (`< |endofprompt|>`), so plain substring matching misses.

The patch registers the additional special tokens one by one through
`backend_tokenizer.add_tokens()` (so `< |endofprompt|>` lands on id 151646,
as `CosyVoice3LM` expects) and overrides `encode()` to normalize the spaced
form and splice special-token ids manually.

## Known limitations

- `inference_cross_lingual` with an empty `prompt_text` still trips the
  `endofprompt` assertion in `llm.py`; use `inference_zero_shot` for English
  (as the test script does).
- `wetext` frontend resources are fetched lazily from ModelScope on first run;
  if that endpoint is blocked the frontend degrades gracefully
  (`no frontend is avaliable`) and synthesis still works.
- `llm.rl.pt` (~2 GB) ships in the model repo but is not needed for base
  inference; you can delete it after download.

## Layout

```
patches/
  cosyvoice-tokenizer.patch   # only source change vs upstream
scripts/
  install-cosyvoice-rocm.sh   # full ROCm install, end to end
  test_cosyvoice3.py          # zh/en zero-shot synthesis + RTF timing
```

## License

This repo's own files are MIT. CosyVoice itself is Apache-2.0
(© FunAudioLLM). Not affiliated with FunAudioLLM or Alibaba.
