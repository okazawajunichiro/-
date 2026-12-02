# 1. 必要なソフトとトンネルツール（localtunnel）をインストール
!apt-get -qq install -y ffmpeg
!pip install -q streamlit librosa numpy music21 yt-dlp
!npm install -g -q localtunnel

# 2. ウェブアプリのコード（app.py）を自動作成
app_code = '''
import os, tempfile, streamlit as st, yt_dlp, librosa, numpy as np
from music21 import stream, note, pitch, chord, harmony, tempo, key, meter, clef, layout, metadata

SHARP_NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
FLAT_NOTES  = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']
FLAT_MAJOR_ROOTS = {5, 10, 3, 8, 1, 6}
FLAT_MINOR_ROOTS = {2, 7, 0, 5, 10, 3}

CHORD_DEFINITIONS = {
    '': [(0, 1.0), (4, 0.9), (7, 0.9)], 'm': [(0, 1.0), (3, 0.9), (7, 0.9)],
    '7': [(0, 1.0), (4, 0.85), (7, 0.8), (10, 0.75)], 'maj7': [(0, 1.0), (4, 0.85), (7, 0.8), (11, 0.75)],
    'm7': [(0, 1.0), (3, 0.85), (7, 0.8), (10, 0.75)], 'm7-5': [(0, 1.0), (3, 0.85), (6, 0.85), (10, 0.75)],
    'sus4': [(0, 1.0), (5, 0.9), (7, 0.9)], 'dim': [(0, 1.0), (3, 0.85), (6, 0.85)],
    'aug': [(0, 1.0), (4, 0.85), (8, 0.85)],
}

def download_youtube_audio(url, temp_dir):
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': os.path.join(temp_dir, "audio.%(ext)s"),
        'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'wav', 'preferredquality': '192'}],
        'quiet': True, 'no_warnings': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return os.path.join(temp_dir, "audio.wav"), info.get('title', 'song')

def analyze(audio_path, song_title, d_weight, b_weight, b_thresh, m_conf):
    y, sr = librosa.load(audio_path)
    y_harm, _ = librosa.effects.hpss(y, margin=3.0)
    t_val, b_frames = librosa.beat.beat_track(y=y_harm, sr=sr)
    bpm = float(t_val[0]) if isinstance(t_val, np.ndarray) else float(t_val)
    b_times = librosa.frames_to_time(b_frames, sr=sr)

    f0, vf, vp = librosa.pyin(y_harm, fmin=librosa.note_to_hz('C3'), fmax=librosa.note_to_hz('C6'), sr=sr)
    midi_notes = librosa.hz_to_midi(np.where((vf) & (vp >= m_conf), f0, np.nan))
    e_times = [t for i, bt in enumerate(b_times) for t in (bt, (bt + b_times[i+1])/2 if i < len(b_times)-1 else bt + 0.25)]
    e_frames = librosa.time_to_frames(e_times, sr=sr)
    melody = []
    for idx in range(len(e_frames)):
        seg = midi_notes[e_frames[idx] : e_frames[idx+1] if idx+1 < len(e_frames) else len(midi_notes)]
        val = seg[~np.isnan(seg)]
        melody.append(int(np.round(np.median(val))) if len(seg) > 0 and len(val)/len(seg) >= 0.4 else None)

    full_c = librosa.feature.chroma_cqt(y=y_harm, sr=sr, fmin=librosa.note_to_hz('C2'), n_octaves=5, bins_per_octave=36, norm=2)
    bass_c = librosa.feature.chroma_cqt(y=y_harm, sr=sr, fmin=librosa.note_to_hz('C1'), n_octaves=3, bins_per_octave=36, norm=2)

    maj_p = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    min_p = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    c_mean = np.mean(full_c, axis=1)
    best_corr, (k_root, k_mode) = -1, (0, 'major')
    for i in range(12):
        for m, prof in [('major', maj_p), ('minor', min_p)]:
            corr = np.corrcoef(c_mean, np.roll(prof, i))[0, 1]
            if corr > best_corr: best_corr, (k_root, k_mode) = corr, (i, m)

    use_flats = (k_root in FLAT_MAJOR_ROOTS) if k_mode == 'major' else (k_root in FLAT_MINOR_ROOTS)
    get_note = lambda idx: FLAT_NOTES[idx % 12] if use_flats else SHARP_NOTES[idx % 12]

    bonuses = {}
    specs = [(0,['','maj7','sus4']),(2,['m','m7']),(4,['m','m7']),(5,['','maj7']),(7,['','7','sus4']),(9,['m','m7']),(11,['m7-5','dim'])] if k_mode=='major' else [(0,['m','m7']),(2,['m7-5','dim']),(3,['','maj7']),(5,['m','m7']),(7,['m','m7','','7','sus4']),(8,['','maj7']),(10,['','7'])]
    for iv, sfxs in specs:
        for s in sfxs: bonuses[SHARP_NOTES[(k_root + iv) % 12] + s] = d_weight

    templates = {}
    for i, n in enumerate(SHARP_NOTES):
        for s, ivs in CHORD_DEFINITIONS.items():
            v = np.zeros(12)
            for iv, w in ivs: v[(i + iv) % 12] = w
            templates[n + s] = (v / np.linalg.norm(v), i)

    bf = librosa.util.sync(full_c, b_frames, aggregate=np.median)
    bb = librosa.util.sync(bass_c, b_frames, aggregate=np.median)
    chords = []
    for i in range(bf.shape[1]):
        ff, fb = bf[:, i], bb[:, i]
        if np.linalg.norm(ff) < 0.1:
            chords.append("N.C."); continue
        ff = ff / np.linalg.norm(ff)
        fb = fb / np.linalg.norm(fb) if np.linalg.norm(fb) > 0.05 else np.zeros(12)
        best_c, best_r, max_s = None, 0, -1
        for cname, (tmpl, r_idx) in templates.items():
            sc = np.dot(ff, tmpl) + fb[r_idx] * b_weight + bonuses.get(cname, 0.0)
            if sc > max_s: max_s, best_c, best_r = sc, cname, r_idx
        b_idx = int(np.argmax(fb))
        if b_idx != best_r and fb[b_idx] >= b_thresh and ((b_idx - best_r) % 12) in {3,4,5,7,10,11}:
            best_c = f"{best_c}/{SHARP_NOTES[b_idx]}"
        chords.append(best_c)

    for i in range(1, len(chords) - 1):
        if chords[i-1] == chords[i+1] and chords[i] != chords[i-1]: chords[i] = chords[i-1]

    def spell_p(m):
        p = pitch.Pitch(m)
        if p.accidental and p.accidental.alter != 0:
            if (use_flats and p.accidental.alter > 0) or (not use_flats and p.accidental.alter < 0): p = p.getEnharmonic()
        return p

    score = stream.Score()
    score.metadata = metadata.Metadata(title=song_title)
    m_part, rh_part, lh_part = stream.Part(id='Melody'), stream.Part(id='PianoRH'), stream.Part(id='PianoLH')
    m_part.insert(0, clef.TrebleClef()); rh_part.insert(0, clef.TrebleClef()); lh_part.insert(0, clef.BassClef())
    m_part.insert(0, tempo.MetronomeMark(number=round(bpm)))
    m21_k = key.Key(get_note(k_root).replace('b', '-'), k_mode)
    for pt in (m_part, rh_part, lh_part):
        pt.insert(0, meter.TimeSignature('4/4')); pt.insert(0, m21_k)
    score.insert(0, layout.StaffGroup([rh_part, lh_part], name='Piano', symbol='brace'))

    bars_txt = []
    for b_idx, st_b in enumerate(range(0, len(chords), 4), 1):
        act = min(4, len(chords) - st_b)
        mm_m = stream.Measure(number=b_idx)
        grp_m = []
        for pv in melody[st_b*2 : (st_b+act)*2]:
            if grp_m and grp_m[-1][0] == pv: grp_m[-1] = (pv, grp_m[-1][1] + 0.5)
            else: grp_m.append((pv, 0.5))
        for pv, dq in grp_m:
            mm_m.append(note.Rest(quarterLength=dq) if pv is None else note.Note(spell_p(pv), quarterLength=dq))
        m_part.append(mm_m)

        rhm, lhm = stream.Measure(number=b_idx), stream.Measure(number=b_idx)
        grp_c, bar_disp = [], []
        for c in chords[st_b : st_b+act]:
            if grp_c and grp_c[-1][0] == c: grp_c[-1] = (c, grp_c[-1][1] + 1)
            else: grp_c.append((c, 1))
        for csym, dur in grp_c:
            if csym == "N.C.":
                rhm.append(note.Rest(quarterLength=dur)); lhm.append(note.Rest(quarterLength=dur))
                bar_disp.append("N.C."); continue
            base, bass_n = csym.split('/') if '/' in csym else (csym, None)
            rn, sfx = (base[:2], base[2:]) if len(base)>=2 and base[1]=='#' else (base[0], base[1:])
            r_i = SHARP_NOTES.index(rn)
            b_i = SHARP_NOTES.index(bass_n) if bass_n else r_i
            disp = f"{get_note(r_i)}{sfx}" + (f"/{get_note(b_i)}" if bass_n else "")
            bar_disp.append(disp)
            try:
                cs = harmony.ChordSymbol(disp.replace('b','-').replace('m7-5','m7b5'))
                cs.writeAsChord = False
                rhm.append(cs)
            except: pass
            rhm.append(chord.Chord([spell_p(60 + ((r_i + iv)%12)) for iv, _ in CHORD_DEFINITIONS.get(sfx, [(0,1)])], quarterLength=dur))
            lhm.append(note.Note(spell_p(36 + b_i), quarterLength=dur))
        rh_part.append(rhm); lh_part.append(lhm)
        bars_txt.append(f"{' '.join(bar_disp):<14}")

    score.insert(0, m_part); score.insert(0, rh_part); score.insert(0, lh_part)
    with tempfile.NamedTemporaryFile(suffix=".musicxml", delete=False) as tmp:
        score.write('musicxml', fp=tmp.name)
        with open(tmp.name, 'rb') as f: xml_bytes = f.read()
        os.remove(tmp.name)

    sheet = "\\n".join(f"{i+1:03d}小節 | " + " | ".join(bars_txt[i:i+4]) + " |" for i in range(0, len(bars_txt), 4))
    safe_name = "".join(c if c not in '<>:"/\\\\|?*' else '_' for c in song_title).strip() + ".musicxml"
    return bpm, f"{get_note(k_root)} {k_mode}", sheet, xml_bytes, safe_name

st.set_page_config(page_title="自動耳コピ＆MuseScore生成", page_icon="🎹")
st.title("🎹 自動耳コピ ＆ MuseScore生成")
with st.sidebar:
    d_w = st.slider("ダイアトニック補正", 0.0, 0.25, 0.12, 0.01)
    b_w = st.slider("ベースルート補正", 0.0, 0.40, 0.20, 0.05)
    b_t = st.slider("オンコード感度", 0.30, 0.90, 0.55, 0.05)
    m_c = st.slider("メロディ感度", 0.20, 0.80, 0.45, 0.05)

t1, t2 = st.tabs(["📺 YouTube", "📁 音声ファイル"])
with t1:
    url = st.text_input("YouTube URL")
    if st.button("耳コピ開始", type="primary") and url:
        with st.spinner("解析中（1分ほどかかります）..."):
            with tempfile.TemporaryDirectory() as td:
                wav, title = download_youtube_audio(url, td)
                st.session_state["res"] = (title, *analyze(wav, title, d_w, b_w, b_t, m_c))
with t2:
    up = st.file_uploader("MP3 / WAVを選択", type=["mp3", "wav", "m4a"])
    if st.button("ファイル解析開始", type="primary") and up:
        with st.spinner("解析中..."):
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, up.name)
                with open(p, "wb") as f: f.write(up.getbuffer())
                st.session_state["res"] = (up.name, *analyze(p, os.path.splitext(up.name)[0], d_w, b_w, b_t, m_c))

if "res" in st.session_state:
    title, bpm, k_name, sheet, xml_b, fname = st.session_state["res"]
    st.success(f"完了: {title} （{bpm:.1f} BPM / {k_name}）")
    st.download_button("📥 MuseScore用ファイル (.musicxml) を保存", xml_b, file_name=fname, type="primary")
    st.code(sheet)
'''
with open("app.py", "w", encoding="utf-8") as f:
    f.write(app_code)

# 3. パスワード（IPアドレス）を表示してウェブアプリを公開
import urllib.request
print("▼ 次の画面でパスワードを求められたら、下の数字を入力してください ▼")
print("パスワード:", urllib.request.urlopen('https://ipv4.icanhazip.com').read().decode('utf8').strip())
print("-" * 50)

!streamlit run app.py & npx localtunnel --port 8501