import torch, sys, time, os
sys.path.append("third_party/Matcha-TTS")
import torchaudio
from cosyvoice.cli.cosyvoice import AutoModel
cosyvoice = AutoModel(model_dir="pretrained_models/Fun-CosyVoice3-0.5B")
print("loaded sample_rate=%s" % cosyvoice.sample_rate, flush=True)
prompt_text = "You are a helpful assistant.< |endofprompt|>希望你以后能够做的比我还好呦。"
prompt_wav = "./asset/zero_shot_prompt.wav"
zh = "你好，我是CosyVoice语音模型。这一段中文由172点16点208点53服务器上的AMD RX 7700 XT显卡实时合成的。"
t1 = time.time()
out = list(cosyvoice.inference_zero_shot(zh, prompt_text, prompt_wav, stream=False))
torchaudio.save("/home/ljq/voice-lab/output/cosy_zh2.wav", out[0]["tts_speech"], cosyvoice.sample_rate)
dur = out[0]["tts_speech"].shape[-1] / cosyvoice.sample_rate
print("ZH %.1fs audio %.1fs RTF %.2f" % (time.time() - t1, dur, (time.time() - t1) / dur), flush=True)
en = "Hello, this is CosyVoice running on an AMD Radeon RX 7700 XT with twelve gigabytes of VRAM."
t2 = time.time()
out = list(cosyvoice.inference_zero_shot(en, prompt_text, prompt_wav, stream=False))
torchaudio.save("/home/ljq/voice-lab/output/cosy_en2.wav", out[0]["tts_speech"], cosyvoice.sample_rate)
dur = out[0]["tts_speech"].shape[-1] / cosyvoice.sample_rate
print("EN %.1fs audio %.1fs RTF %.2f" % (time.time() - t2, dur, (time.time() - t2) / dur), flush=True)
print("ALL_OK")
