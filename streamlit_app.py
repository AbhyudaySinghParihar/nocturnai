# NocturnAI, Birds of the Shadows: owls and nightjars of Central India
# BirdNET features + a small classifier trained on Xeno-canto recordings, averaged with BirdNET's own scores.
import os, io, json, html, importlib.util
import numpy as np, pandas as pd, librosa, librosa.display, joblib, streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ai_edge_litert.interpreter import Interpreter, OpResolverType

st.set_page_config(page_title="NocturnAI", page_icon="🦉", layout="wide")

# ---------------- settings and text ----------------
CFG = json.load(open("config.json"))
TXT = json.load(open("content.json", encoding="utf-8"))
SPECIES, SCI = CFG["species"], CFG["scientific"]
PIECE_T, LOC_T, NOT_SURE = CFG["piece_threshold"], CFG["location_threshold"], CFG.get("not_sure", 0.6)
INFO = TXT["species"]
COLOR = {s: INFO[s]["color"] for s in SPECIES}
SAMPLES = json.load(open("samples/samples.json", encoding="utf-8")) if os.path.exists("samples/samples.json") else []
FEEDBACK = TXT.get("feedback_url", "")
def credit(x): return f"Xeno-canto XC{x['xc']} by {x['recordist']} ({x['country']}), licence: {x['licence']}"
def hindi(s): return INFO[s].get("hindi", "")
def full_name(s): return f"{s} ({hindi(s)})" if hindi(s) else s
SR, CHUNK, BATCH, MAX_SECONDS = 48000, 3 * 48000, 20, 120

# ---------------- models (loaded once, then reused) ----------------
@st.cache_resource(show_spinner="Waking up the owls… (loading BirdNET)")
def load_models():
    models = os.path.dirname(importlib.util.find_spec("birdnetlib").origin) + "/models/analyzer/"
    # plain TFLite (no XNNPACK delegate): the feature layer stays readable and memory stays ~400 MB
    # read the model into memory ourselves (more reliable than letting LiteRT open the file)
    path = models + "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"
    if not os.path.exists(path) or os.path.getsize(path) != 51726412:
        st.error("The BirdNET model did not install correctly on the server. Please try again in a few minutes.")
        st.stop()
    model_bytes = open(path, "rb").read()
    net = Interpreter(model_content=model_bytes, num_threads=os.cpu_count(),
                      experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    i, o = net.get_input_details()[0]["index"], net.get_output_details()[0]["index"]
    net.resize_tensor_input(i, [BATCH, CHUNK]); net.allocate_tensors()
    net.set_tensor(i, np.zeros((BATCH, CHUNK), dtype="float32")); net.invoke()   # warm-up
    geo_bytes = open(models + "BirdNET_GLOBAL_6K_V2.4_MData_Model_V2_FP16.tflite", "rb").read()
    geo = Interpreter(model_content=geo_bytes)
    geo.allocate_tensors()
    labels = [l.strip() for l in open(models + "BirdNET_GLOBAL_6K_V2.4_Labels.txt")]
    idx = [next(k for k, l in enumerate(labels) if l.startswith(SCI[s] + "_")) for s in SPECIES]
    clf = joblib.load("night_bird_classifier.joblib")
    return dict(keep=(model_bytes, geo_bytes), net=net, IN=i, OUT=o, geo=geo, labels=labels, idx=idx, clf=clf,
                G_IN=geo.get_input_details()[0]["index"], G_OUT=geo.get_output_details()[0]["index"])

M = load_models()

def norm(p): return p / p.sum() if p.sum() > 0 else p

def run_birdnet(y):
    net, IN, OUT = M["net"], M["IN"], M["OUT"]
    n = max(1, int(np.ceil(len(y) / CHUNK)))
    embs, scores = [], []
    for start in range(0, n, BATCH):
        x = np.zeros((BATCH, CHUNK), dtype="float32")
        k_max = min(BATCH, n - start)
        for k in range(k_max):
            piece = y[(start + k) * CHUNK:(start + k + 1) * CHUNK]
            x[k, :len(piece)] = piece
        net.set_tensor(IN, x); net.invoke()
        embs.append(net.get_tensor(OUT - 1)[:k_max].copy())
        scores.append(1 / (1 + np.exp(-np.clip(net.get_tensor(OUT)[:k_max], -15, 15))))
    return np.vstack(embs), np.vstack(scores)

def analyze(audio_bytes):
    """The core: returns everything the pages need for one recording."""
    y, _ = librosa.load(io.BytesIO(audio_bytes), sr=SR, mono=True, duration=MAX_SECONDS)
    emb, sc = run_birdnet(y)
    idx, clf = M["idx"], M["clf"]
    bn8 = sc[:, idx]
    bird = bn8.max(axis=1)
    use = bird >= PIECE_T
    heard = bool(use.any())
    if not heard:
        use = np.zeros(len(bird), bool); use[np.argsort(-bird)[:3]] = True
    classes = list(clf.classes_)
    po = clf.predict_proba(emb)[:, [classes.index(s) for s in SPECIES]]
    piece_p = np.array([(norm(a) + norm(b)) / 2 for a, b in zip(po, bn8)])
    p = (norm(po[use].mean(axis=0)) + norm(bn8[use].mean(axis=0))) / 2
    best = int(p.argmax())
    top_any = int(sc.max(axis=0).argmax())
    other = M["labels"][top_any].split("_")[1] if (top_any not in idx and sc.max() >= 0.5) else None
    return dict(y=y, p=p, best=best, heard=heard, use=use, bird=bird, piece_p=piece_p, other=other)

def verdict_of(r):
    s, conf = SPECIES[r["best"]], r["p"][r["best"]]
    if not r["heard"]:
        return "No clear call", f"I could not clearly hear any of the 8 night birds I know. Closest match: {full_name(s)}, but treat it as a guess."
    if conf < NOT_SURE:
        return "Not sure", f"It may be {full_name(s)} ({conf:.0%}), but the call is not clear enough to be sure."
    return "Identified", f"Most likely {full_name(s)}, with {conf:.0%} confidence."

# ---------------- pictures ----------------
def result_card(r):
    s = SPECIES[r["best"]]; status, text = verdict_of(r)
    badge = {"Identified": "#16A34A", "Not sure": "#D97706", "No clear call": "#6B7280"}[status]
    bars = ""
    for i in np.argsort(-r["p"])[:3]:
        sp = SPECIES[i]
        bars += (f"<div class='bar-row'><span class='bar-name'>{html.escape(full_name(sp))}</span>"
                 f"<div class='bar-track'><div class='bar-fill' style='width:{r['p'][i]*100:.0f}%;background:{COLOR[sp]}'></div></div>"
                 f"<span class='bar-val'>{r['p'][i]:.0%}</span></div>")
    note = INFO[s].get("note", "")
    note_html = f"<div class='field-note'>📝 <b>Field notes:</b> {html.escape(note)}</div>" if note else ""
    other = (f"<div class='other'>ℹ️ BirdNET's strongest match in the whole recording is <b>{html.escape(r['other'])}</b>, "
             f"which this detector does not cover.</div>") if r["other"] else ""
    return (f"<div class='card' style='border-left:8px solid {COLOR[s]}'>"
            f"<span class='badge' style='background:{badge}'>{status}</span>"
            f"<div class='big-name'>{html.escape(s)}</div><div class='hindi'>{html.escape(hindi(s))}</div>"
            f"<div class='sci'>{html.escape(SCI[s])}</div><p>{html.escape(text)}</p>{bars}{note_html}{other}</div>")

def timeline(r):
    t = np.arange(len(r["bird"])) * 3
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for i in np.argsort(-r["p"])[:3]:
        sp = SPECIES[i]
        ax.plot(t + 1.5, r["piece_p"][:, i] * np.minimum(1, r["bird"] / PIECE_T), "-o", ms=3, lw=2,
                color=COLOR[sp], label=full_name(sp))
    ax.fill_between(t + 1.5, 0, 1, where=~r["use"], color="#94A3B8", alpha=0.15, step="mid", label="no clear call")
    ax.set_ylim(0, 1.02); ax.set_xlabel("Time in recording (seconds)"); ax.set_ylabel("Call strength")
    ax.set_title("When did each bird call?", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout(); return fig

def spectrogram(y):
    fig, ax = plt.subplots(figsize=(9, 2.6))
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y[:SR * 30], n_fft=2048, hop_length=512)), ref=np.max)
    librosa.display.specshow(S, sr=SR, hop_length=512, x_axis="time", y_axis="hz", ax=ax, cmap="magma")
    ax.set_ylim(0, 6000); ax.set_title("Spectrogram: the sound as a picture (first 30 s, 0–6 kHz)", fontsize=10)
    fig.tight_layout(); return fig

def best_clip(r):
    k = int(np.argmax(np.where(r["use"], r["piece_p"][:, r["best"]], -1)))
    return r["y"][k * CHUNK:(k + 1) * CHUNK].astype("float32"), k * 3

def location_note(r, lat, lon, month):
    week = -1 if not month else (int(month) - 1) * 4 + 2
    geo = M["geo"]
    geo.set_tensor(M["G_IN"], np.array([[lat, lon, week]], dtype="float32")); geo.invoke()
    occ = geo.get_tensor(M["G_OUT"])[0][M["idx"]]
    rows = "".join(
        f"<tr><td>{html.escape(full_name(SPECIES[i]))}</td><td>{occ[i]:.3f}</td><td>"
        + ("<span style='color:#DC2626;font-weight:600'>would be HIDDEN</span>" if occ[i] < LOC_T else "shown")
        + "</td></tr>" for i in np.argsort(-r["p"])[:3])
    return (f"<div class='card loc'><b>📍 Location check</b> ({lat:.2f}, {lon:.2f}"
            + (f", month {int(month)}" if month else "") + ")<br>"
            "<table><tr><th>Species</th><th>BirdNET range score</th><th>BirdNET's location filter</th></tr>"
            f"{rows}</table><small>In my tests, BirdNET's location filter removed the true species in 43% of Indian "
            "recordings, so NocturnAI shows the check but never uses it to hide a bird.</small></div>")

# ---------------- look ----------------
st.markdown("""<style>
.hero {background: linear-gradient(135deg,#1E1B4B 0%,#4C1D95 55%,#B45309 100%); color:#fff; padding:26px 30px;
       border-radius:18px; margin-bottom:10px; position:relative; overflow:hidden}
.hero h1 {color:#fff !important; margin:0; padding:0; font-size:2.3em}
.hero .sub {font-size:1.35em; color:#E9D5FF; font-style:italic}
.hero .hi {font-size:1.15em; color:#FDE68A}
.hero p {color:#E0E7FF; margin:6px 0 0}
.hero .moon {position:absolute; right:34px; top:22px; width:72px; height:72px; border-radius:50%;
       background:radial-gradient(circle at 35% 35%,#FEF3C7,#FCD34D); box-shadow:0 0 45px #FCD34D}
.card {border:1px solid #CBD5E188; border-radius:14px; padding:16px 18px; margin-bottom:10px}
.badge {color:#fff; padding:3px 10px; border-radius:999px; font-size:.8em; font-weight:600}
.big-name {font-size:1.6em; font-weight:700; margin-top:6px}
.hindi {font-size:1.25em; color:#B45309}
.sci {font-style:italic; opacity:.7; margin-bottom:6px}
.bar-row {display:flex; align-items:center; gap:8px; margin:5px 0}
.bar-name {width:45%; font-size:.9em}
.bar-track {flex:1; background:#E2E8F0; border-radius:999px; height:12px}
.bar-fill {height:12px; border-radius:999px}
.bar-val {width:42px; text-align:right; font-weight:600}
.field-note {margin-top:10px; background:#FEF3C7; color:#78350F; padding:8px 10px; border-radius:10px}
.other {margin-top:8px; font-size:.9em; opacity:.85}
.loc table {width:100%; margin:6px 0; font-size:.9em}
.bird-grid {display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:14px}
.bird {border-radius:14px; padding:14px; border:1px solid #CBD5E188}
button[kind="primary"], [data-testid="stBaseButton-primary"] {background:linear-gradient(90deg,#7C3AED,#D97706) !important;
       border:none !important; color:#fff !important; font-weight:600 !important}
.stTabs [aria-selected="true"] {color:#7C3AED !important}
</style>""", unsafe_allow_html=True)

st.markdown(f"<div class='hero'><div class='moon'></div><h1>🦉 {html.escape(TXT['site_title'])}</h1>"
            f"<div class='sub'>{html.escape(TXT.get('subtitle', ''))}</div>"
            f"<div class='hi'>{html.escape(TXT.get('site_title_hindi', ''))}</div>"
            f"<p>{html.escape(TXT['tagline'])}</p></div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🎧 Identify", "🌙 Night survey", "🪶 Meet the birds", "ℹ️ About"])
AUDIO_TYPES = ["mp3", "wav", "m4a", "flac", "ogg"]

with tab1:
    left, right = st.columns(2)
    with left:
        up = st.file_uploader("Upload a recording (the first 2 minutes are analyzed)", type=AUDIO_TYPES)
        rec = st.audio_input("…or record with your microphone")
        sample = None
        if SAMPLES:
            choice = st.selectbox("…or try a sample recording", ["(none)"] + [x["species"] for x in SAMPLES])
            if choice != "(none)":
                sample = next(x for x in SAMPLES if x["species"] == choice)
                ys, srs = librosa.load(sample["file"], sr=None, mono=True)
                st.audio(ys / max(1e-9, float(np.abs(ys).max())) * 0.9, sample_rate=srs)   # louder copy, for listening only
                st.caption("Sample: " + credit(sample) + ". Samples were part of the training data, so try your own recordings for a real test.")
        with st.expander("📍 Optional: where and when was it recorded?"):
            lat = st.number_input("Latitude (e.g. 22.72 for Indore)", value=None, min_value=-90.0, max_value=90.0, format="%.4f")
            lon = st.number_input("Longitude (e.g. 75.86 for Indore)", value=None, min_value=-180.0, max_value=180.0, format="%.4f")
            month = st.selectbox("Month", [None] + list(range(1, 13)),
                                 format_func=lambda m: "Any month" if m is None else str(m))
        go = st.button("Identify the bird", type="primary", use_container_width=True)
    if up is not None:
        source = up.getvalue()
    elif rec is not None:
        source = rec.getvalue()
    elif sample is not None:
        source = open(sample["file"], "rb").read()
    else:
        source = None
    if go and source is None:
        left.warning("Please upload or record a sound first.")
    if go and source is not None:
        with st.spinner("Listening…"):
            r = analyze(source)
        with right:
            st.markdown(result_card(r), unsafe_allow_html=True)
            clip, start = best_clip(r)
            st.caption(f"🔊 The piece it relied on most ({start}–{start+3} s):")
            st.audio(clip / max(1e-9, float(np.abs(clip).max())) * 0.9, sample_rate=SR)   # louder copy, for listening only
            if FEEDBACK:
                st.link_button("💬 Was it right? Tell me (1 minute)", FEEDBACK, use_container_width=True)
        st.pyplot(timeline(r)); st.pyplot(spectrogram(r["y"]))
        if lat is not None and lon is not None:
            st.markdown(location_note(r, lat, lon, month), unsafe_allow_html=True)

with tab2:
    st.write("Upload all the recordings from one night. You get one table, a summary chart and a CSV file.")
    files = st.file_uploader("Recordings", type=AUDIO_TYPES, accept_multiple_files=True, key="survey")
    if st.button("Analyze all", type="primary") and files:
        rows, bar = [], st.progress(0.0)
        for n, f in enumerate(files):
            try:
                r = analyze(f.getvalue()); status, _ = verdict_of(r); s = SPECIES[r["best"]]
                rows.append({"file": f.name, "result": status, "species": s, "hindi": hindi(s),
                             "confidence": round(float(r["p"][r["best"]]), 2),
                             "seconds with calls": int(r["use"].sum() * 3) if r["heard"] else 0})
            except Exception as e:
                rows.append({"file": f.name, "result": f"error: {str(e)[:40]}"})
            bar.progress((n + 1) / len(files))
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
        st.download_button("⬇️ Download results (CSV)", df.to_csv(index=False), "night_survey_results.csv", "text/csv")
        sure = df[df.result == "Identified"]
        counts = sure.species.value_counts().reindex(SPECIES, fill_value=0) if len(sure) else pd.Series(0, index=SPECIES)
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.barh([full_name(s) for s in SPECIES], counts.values, color=[COLOR[s] for s in SPECIES])
        ax.invert_yaxis(); ax.set_xlabel("Recordings identified with confidence")
        ax.set_title(f"Night survey summary: {len(df)} recordings", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); st.pyplot(fig)

with tab3:
    cards = ""
    for s in SPECIES:
        i = INFO[s]
        cards += (f"<div class='bird' style='border-top:6px solid {i['color']}'>"
                  f"<div class='big-name'>{html.escape(s)}</div><div class='hindi'>{html.escape(i.get('hindi', ''))}</div>"
                  f"<div class='sci'>{html.escape(SCI[s])}</div>"
                  + (f"<p>{html.escape(i['note'])}</p>" if i.get("note") else "")
                  + f"<a href='https://xeno-canto.org/species/{i['xc']}' target='_blank'>🔊 Hear it on Xeno-canto</a></div>")
    st.markdown(f"<div class='bird-grid'>{cards}</div>", unsafe_allow_html=True)

with tab4:
    st.markdown(TXT["about"])
    st.markdown(
        "### How well it works\n"
        "Tested on **370 Xeno-canto recordings**, each tested once by a model that had never heard "
        "that recordist (5-fold cross-validation).\n\n"
        "| | Accuracy |\n|---|---|\n"
        "| BirdNET alone (8 species) | 88.9% |\n| My model alone | 84.1% |\n"
        "| **NocturnAI (both combined)** | **89.2%** |\n| When it is confident (≥ 60%) | **96.2%** (85% of recordings) |\n"
        "| Recordings newer than BirdNET's training data | 79.2% |\n\n"
        "**Weakest species:** Indian Eagle-Owl and Brown Fish Owl, often confused with Mottled Wood Owl.\n\n"
        "**Finding:** BirdNET's location filter removed the true species in **43% of Indian recordings** "
        "(0% in Sri Lanka, Thailand, Nepal and China). NocturnAI shows the location check but never uses it.\n\n"
        "### Credits\nRecordings: Xeno-canto and its recordists (mostly CC BY-NC-SA). "
        "Sound features: BirdNET (Cornell Lab of Ornithology and Chemnitz University of Technology, CC BY-NC-SA 4.0).\n\n"
        "")
    if FEEDBACK:
        st.markdown(f"**Tried it?** [Tell me if it was right]({FEEDBACK}). Every answer helps me find where it fails.")
    if SAMPLES:
        st.markdown("**Sample recordings:** " + " · ".join(f"{x['species']}: {credit(x)}" for x in SAMPLES))
    st.markdown("NocturnAI does not save your recordings or your location.")
    st.markdown(f"Built by Abhyuday Singh Parihar · <a href='{TXT['github']}' target='_blank'>Code on GitHub</a>",
                unsafe_allow_html=True)
