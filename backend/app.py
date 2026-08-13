import os
import tempfile
import torch
import pandas as pd
import numpy as np
import librosa
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from fuzzywuzzy import fuzz

# ── Setup path ────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, '..', 'data')
FRONTEND_DIR= os.path.join(BASE_DIR, '..', 'frontend')

# ── Flask app ─────────────────────────────────────────────────
app = Flask(__name__, static_folder=FRONTEND_DIR)
CORS(app)

# ── CPU-friendly config ──────────────────────────────────────
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

cpu_count = os.cpu_count() or 1
cpu_threads = max(1, min(4, cpu_count))
torch.set_num_threads(cpu_threads)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
try:
    torch.backends.mkldnn.enabled = True
except Exception:
    pass

# ── Load database ─────────────────────────────────────────────
print('Loading database...')
df_db = pd.read_csv(os.path.join(DATA_DIR, 'juz30_database.csv'))
print(f'Database loaded: {len(df_db)} ayat')

# ── Load model ASR ────────────────────────────────────────────
print('Loading Whisper model...')

model = WhisperForConditionalGeneration.from_pretrained(
    'tarteel-ai/whisper-base-ar-quran',
    attn_implementation='sdpa',
)
processor = WhisperProcessor.from_pretrained('tarteel-ai/whisper-base-ar-quran')

model.to(torch.device('cpu'))
model.eval()

model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language='ar', task='transcribe')
model.generation_config.forced_decoder_ids = model.config.forced_decoder_ids
no_timestamps_token = processor.tokenizer.encode('<|notimestamps|>', add_special_tokens=False)
if no_timestamps_token:
    model.generation_config.no_timestamps_token_id = no_timestamps_token[0]

model.config.use_cache = True
model.generation_config.use_cache = True
model.generation_config.max_new_tokens = 320
model.generation_config.num_beams = 1
model.generation_config.do_sample = False
model.generation_config.early_stopping = True
model.generation_config.length_penalty = 1.0

print('Model loaded!')
print('use_cache:', model.generation_config.use_cache)
print('num_beams:', model.generation_config.num_beams)
print('max_new_tokens:', model.generation_config.max_new_tokens)
print('eos_token_id:', model.generation_config.eos_token_id)
print('forced_decoder_ids (config):', getattr(model.config, 'forced_decoder_ids', None))
print('Model loaded!')

# ── Fungsi preprocessing teks Arab ───────────────────────────
import re
HARAKAT     = re.compile(r'[\u064B-\u065F\u0670]')
AYAT_NUM    = re.compile(r'[\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED﴿﴾\u0660-\u0669]')
TATWEEL     = re.compile(r'\u0640')
NON_ARAB    = re.compile(r'[^\u0600-\u06FF\s]')

def preprocess_arab(teks):
    if not isinstance(teks, str):
        return ''
    teks = AYAT_NUM.sub('', teks)
    teks = HARAKAT.sub('', teks)
    teks = TATWEEL.sub('', teks)
    # Normalisasi Alef
    teks = re.sub(r'[أإآٱ]', 'ا', teks)
    # Normalisasi Alef Maqsura dan Ta Marbuta
    teks = teks.replace('ى', 'ي')
    teks = teks.replace('ة', 'ه')
    teks = NON_ARAB.sub('', teks)
    return ' '.join(teks.split())

# Siapkan kolom clean di database
if 'teks_arab_clean' not in df_db.columns:
    df_db['teks_arab_clean'] = df_db['teks_arab'].apply(preprocess_arab)

# ── Fungsi preprocessing audio ───────────────────────────────
def preprocess_audio(audio_arr, sr=16000):
    audio_arr = np.asarray(audio_arr, dtype=np.float32)
    if audio_arr.size == 0:
        return audio_arr

    audio_arr, _ = librosa.effects.trim(audio_arr, top_db=25)
    if audio_arr.size == 0:
        return audio_arr

    peak = np.max(np.abs(audio_arr))
    if peak > 0:
        audio_arr = audio_arr / peak
    return audio_arr.astype(np.float32, copy=False)

# ── Fungsi transkripsi audio ─────────────────────────────────
def transkripsi_audio(audio_arr, sr=16000):
    audio_arr = preprocess_audio(audio_arr, sr=sr)
    if audio_arr.size == 0:
        return ''

    duration = len(audio_arr) / float(sr)
    if duration <= 30:
        inputs = processor(
            audio_arr,
            sampling_rate=sr,
            return_tensors='pt',
            padding=True,
        )
        input_features = inputs.input_features.to(model.device)

        with torch.inference_mode():
            generated_ids = model.generate(
                input_features,
                max_new_tokens=model.generation_config.max_new_tokens,
                num_beams=model.generation_config.num_beams,
                do_sample=model.generation_config.do_sample,
                use_cache=model.generation_config.use_cache,
                early_stopping=model.generation_config.early_stopping,
                length_penalty=model.generation_config.length_penalty,
            )

        return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

    chunk_seconds = 25
    step_seconds = 15
    chunks = []
    start = 0.0
    end = len(audio_arr) / float(sr)

    while start < end:
        chunk_end = min(end, start + chunk_seconds)
        start_sample = int(start * sr)
        end_sample = int(chunk_end * sr)
        chunk_audio = audio_arr[start_sample:end_sample]
        if chunk_audio.size > 0:
            chunks.append((start, chunk_end, chunk_audio))
        start += step_seconds

    partial_texts = []
    for _, _, chunk_audio in chunks:
        inputs = processor(
            chunk_audio,
            sampling_rate=sr,
            return_tensors='pt',
            padding=True,
        )
        input_features = inputs.input_features.to(model.device)

        with torch.inference_mode():
            generated_ids = model.generate(
                input_features,
                max_new_tokens=model.generation_config.max_new_tokens,
                num_beams=model.generation_config.num_beams,
                do_sample=model.generation_config.do_sample,
                use_cache=model.generation_config.use_cache,
                early_stopping=model.generation_config.early_stopping,
                length_penalty=model.generation_config.length_penalty,
            )
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        if text:
            partial_texts.append(text)

    return ' '.join(partial_texts).strip()

# ── Fungsi fuzzy matching ─────────────────────────────────────
def fuzzy_match_ayat(teks_asr, df_db, threshold=60):
    teks_clean = preprocess_arab(teks_asr)
    if not teks_clean:
        return pd.DataFrame()

    hasil = []
    for _, row in df_db.iterrows():
        ref = row['teks_arab_clean']
        skor = (
            fuzz.partial_ratio(teks_clean, ref)    * 0.60 +
            fuzz.token_set_ratio(teks_clean, ref)  * 0.20 +
            fuzz.token_sort_ratio(teks_clean, ref) * 0.20
        )
        if skor >= threshold:
            hasil.append({**row.to_dict(), 'skor': round(skor, 2)})

    return pd.DataFrame(hasil)

# ── Fungsi deteksi range ayat ─────────────────────────────────
def deteksi_range_ayat(teks_asr, df_db, threshold=60, max_gap=3):
    df_kandidat = fuzzy_match_ayat(teks_asr, df_db, threshold=threshold)
    if df_kandidat.empty:
        return None
    print('=== SEMUA KANDIDAT (nomor_ayat, skor) ===')
    print(df_kandidat[['nomor_surat', 'nomor_ayat', 'skor']].sort_values(['nomor_surat', 'nomor_ayat']).to_string())
    print('==========================================')

    surat_dominan = df_kandidat['nomor_surat'].value_counts().idxmax()
    df_surat = df_kandidat[df_kandidat['nomor_surat'] == surat_dominan].sort_values('nomor_ayat')

    if df_surat.empty:
        return None

    nomor_ayat_list = sorted(set(int(x) for x in df_surat['nomor_ayat']))
    if len(nomor_ayat_list) <= 1:
        ayat_mulai_final = nomor_ayat_list[0]
        ayat_selesai_final = nomor_ayat_list[0]
    else:
        skor_lookup = df_surat.set_index('nomor_ayat')['skor'].to_dict()
        ayat_kuat = {a for a in nomor_ayat_list if skor_lookup.get(a, 0) >= threshold}
        best_span = None
        for start_idx in range(len(nomor_ayat_list)):
            for end_idx in range(start_idx + 1, len(nomor_ayat_list)):
                span = nomor_ayat_list[start_idx:end_idx + 1]
                if len(span) <= 1:
                    continue
                gaps = [span[i] - span[i - 1] for i in range(1, len(span))]
                if not all(gap <= max_gap + 1 for gap in gaps):
                    continue
                # Span cuma valid kalau ayat pertama & terakhirnya "kuat" (lolos threshold asli).
                # Ayat di tengah boleh lemah (itu gap-filling), tapi ujung-ujungnya harus solid.
                if span[0] not in ayat_kuat or span[-1] not in ayat_kuat:
                    continue
                candidate = (len(span), span[0], span[-1])
                if best_span is None or candidate[0] > best_span[0]:
                    best_span = candidate

        if best_span is None:
            ayat_mulai_final = nomor_ayat_list[0]
            ayat_selesai_final = nomor_ayat_list[-1]
        else:
            ayat_mulai_final = best_span[1]
            ayat_selesai_final = best_span[2]
    df_final = df_db[
        (df_db['nomor_surat'] == surat_dominan) &
        (df_db['nomor_ayat']  >= ayat_mulai_final) &
        (df_db['nomor_ayat']  <= ayat_selesai_final)
    ].sort_values('nomor_ayat').reset_index(drop=True)

    skor_map = df_surat.set_index('nomor_ayat')['skor'].to_dict()
    df_final['skor'] = df_final['nomor_ayat'].map(skor_map).fillna(0)

    return {
        'nomor_surat' : int(surat_dominan),
        'nama_surat'  : df_final['nama_surat'].iloc[0],
        'ayat_mulai'  : int(ayat_mulai_final),
        'ayat_selesai': int(ayat_selesai_final),
        'detail_ayat' : df_final[['nomor_ayat', 'nama_surat', 'nomor_surat',
        'teks_arab', 'terjemahan_id', 'skor']].to_dict('records')
    }

# ══════════════════════════════════════════════════════════════
# ENDPOINT
# ══════════════════════════════════════════════════════════════

# ── Serve frontend ────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory(FRONTEND_DIR, 'index.html')

@app.route('/<path:filename>')
def frontend_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)

# ── GET /quran — daftar surat + ayat ─────────────────────────
@app.route('/quran', methods=['GET'])
def get_quran():
    surats = []
    for nomor_surat, group in df_db.groupby('nomor_surat'):
        ayat_list = []
        for _, row in group.iterrows():
            ayat_list.append({
                'nomor_ayat' : int(row['nomor_ayat']),
                'teks_arab'  : row['teks_arab'],
                'terjemahan' : row['terjemahan_id'],
            })
        surats.append({
            'nomor_surat': int(nomor_surat),
            'nama_surat' : group['nama_surat'].iloc[0],
            'total_ayat' : len(group),
            'ayat'       : ayat_list,
        })
    return jsonify({'surats': surats})

# ── POST /identifikasi — proses audio ────────────────────────
@app.route('/identifikasi', methods=['POST'])
def identifikasi():
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file audio'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Nama file kosong'}), 400

    try:
        # Load audio
        audio_bytes = file.read()
        if len(audio_bytes) == 0:
            return jsonify({'error': 'File audio kosong'}), 400

        ext = os.path.splitext(file.filename)[1] or '.tmp'
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            audio_arr, sr = librosa.load(tmp_path, sr=16000, mono=True)
            audio_arr = audio_arr.astype(np.float32, copy=False)
        finally:
            os.remove(tmp_path)

        # Transkripsi ASR tetap mengikuti alur yang sama seperti laporan
        teks_asr = transkripsi_audio(audio_arr, sr=16000)

        if not teks_asr:
            return jsonify({'error': 'Tidak ada teks yang berhasil ditranskripsi'}), 400

        # Deteksi ayat
        hasil = deteksi_range_ayat(teks_asr, df_db, threshold=60, max_gap=1)

        if hasil is None:
            return jsonify({'error': 'Ayat tidak ditemukan dalam database Juz 30'}), 404

        # Format response
        ayat_response = []
        for ayat in hasil['detail_ayat']:
            ayat_response.append({
                'nomor_ayat'  : int(ayat['nomor_ayat']),
                'nomor_surat' : int(ayat['nomor_surat']),
                'nama_surat'  : ayat['nama_surat'],
                'teks_arab'   : ayat['teks_arab'],
                'terjemahan'  : ayat['terjemahan_id'],
                'skor'        : round(float(ayat['skor']), 1),
            })

        return jsonify({
            'transkripsi' : teks_asr,
            'nomor_surat' : hasil['nomor_surat'],
            'nama_surat'  : hasil['nama_surat'],
            'ayat_mulai'  : hasil['ayat_mulai'],
            'ayat_selesai': hasil['ayat_selesai'],
            'jumlah_ayat' : len(ayat_response),
            'ayat'        : ayat_response,
        })

    except Exception as e:
        return jsonify({'error': f'Terjadi kesalahan: {str(e)}'}), 500

# ── Run ───────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=False)
