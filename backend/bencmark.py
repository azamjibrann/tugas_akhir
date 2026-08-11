import time
import torch, os
import librosa
from transformers import pipeline, WhisperForConditionalGeneration, WhisperProcessor

torch.set_num_threads(os.cpu_count())
print('CPU threads:', torch.get_num_threads())

t0 = time.time()
model = WhisperForConditionalGeneration.from_pretrained(
    'tarteel-ai/whisper-base-ar-quran',
    attn_implementation='sdpa',
)
processor = WhisperProcessor.from_pretrained('tarteel-ai/whisper-base-ar-quran')
asr = pipeline(
    'automatic-speech-recognition',
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    device=-1,
)
print(f'Load model: {time.time()-t0:.2f}s')

# GANTI path ini ke file audio hasil test kamu (yang sama kayak yang dites di web)
AUDIO_PATH = r'D:\Skripsi\FINAL\identifikasi_ayat\test_fitar.mp3'

t0 = time.time()
audio_arr, sr = librosa.load(AUDIO_PATH, sr=16000, mono=True)
print(f'Durasi audio: {len(audio_arr)/16000:.2f} detik | load: {time.time()-t0:.2f}s')

t0 = time.time()
hasil = asr(
    {'array': audio_arr, 'sampling_rate': 16000},
    return_timestamps=False,
    generate_kwargs={'max_new_tokens': 440},
)
print(f'ASR murni: {time.time()-t0:.2f}s')
print('Teks:', hasil['text'])