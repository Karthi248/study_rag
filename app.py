import hmac
import inspect
import json
import os
import re
import threading
import time

import streamlit as st
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

import rag_engine as rag

# Override on Render with an environment variable if Google retires this model again.
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

st.set_page_config(
    page_title="Study Buddy",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------
# Look & feel
# --------------------------------------------------------------------------
st.markdown(
    """
<style>
/* layout: tighter on phones, room for the big input at the bottom */
.block-container {padding-top: 1.2rem; padding-bottom: 8rem; max-width: 760px;}
footer, .stAppDeployButton, [data-testid="stDecoration"] {display: none !important;}

/* don't grey-out the page while Streamlit reruns (makes switching feel instant) */
[data-stale="true"] {opacity: 1 !important;}

/* title */
.app-title {font-size: 1.7rem; font-weight: 800; letter-spacing: -0.02em; margin: 0;}
.app-sub {opacity: .65; font-size: .9rem; margin: 0 0 .6rem 0;}

/* chat bubbles */
[data-testid="stChatMessage"] {
    background: rgba(127,127,127,.09);
    border-radius: 18px;
    padding: .85rem 1rem;
    margin-bottom: .55rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: rgba(124,156,255,.16);
}
[data-testid="stChatMessage"] p {line-height: 1.55;}

/* BIG chat box (16px font also stops iOS zooming in on focus) */
[data-testid="stChatInput"] {border-radius: 28px;}
[data-testid="stChatInput"] textarea {
    font-size: 16px !important;
    min-height: 54px !important;
    padding-top: 14px !important;
}

/* subject pills */
[data-testid="stPills"] button, [data-testid="stPills"] [role="option"] {
    border-radius: 999px; font-weight: 600;
}

/* small "typing" dots shown while we wait for the first word */
.dots span {display:inline-block; width:8px; height:8px; margin:0 3px; border-radius:50%;
            background: currentColor; opacity:.3; animation: blink 1.2s infinite;}
.dots span:nth-child(2) {animation-delay:.2s;} .dots span:nth-child(3) {animation-delay:.4s;}
@keyframes blink {0%,80%,100%{opacity:.25} 40%{opacity:1}}

/* header row stays on ONE line on phones (title left, buttons right) */
.st-key-header [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; align-items: center; gap: .4rem;}
.st-key-header [data-testid="stColumn"] {min-width: 0 !important; width: auto !important; flex: 0 0 auto !important;}
.st-key-header [data-testid="stColumn"]:first-child {flex: 1 1 0 !important;}

@media (max-width: 640px) {
    .block-container {padding-left: .8rem; padding-right: .8rem;}
    .app-title {font-size: 1.4rem;}
}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Cached singletons
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_store():
    store = rag.IndexStore()
    store.start_warmup()  # builds every subject's index in the background
    return store


@st.cache_resource(show_spinner=False)
def get_client():
    key = os.environ.get("GEMINI_API_KEY")
    return genai.Client(api_key=key) if key else None


@st.cache_data(show_spinner=False, max_entries=48)
def get_figs(path, page_no, terms):
    return rag.extract_figures(path, page_no, set(terms))


# ---- saved chats + settings (survive refresh / closing the browser) ----
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(rag.BASE_DIR, "data"))
STATE_FILE = os.path.join(DATA_DIR, "state.json")
_save_lock = threading.Lock()
SETTING_KEYS = {"allow_general": False, "show_figs": True, "debug": False}


def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_state():
    try:
        hist_all = {k: v[-80:] for k, v in st.session_state["hist"].items()}
        data = {
            "hist": hist_all,
            "settings": {k: st.session_state.get(k, d) for k, d in SETTING_KEYS.items()},
            "subject": st.session_state.get("subject"),
        }
        with _save_lock:
            os.makedirs(DATA_DIR, exist_ok=True)
            tmp = STATE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, STATE_FILE)
    except Exception:
        pass  # saving is best-effort; never break the app


store = get_store()
client = get_client()

if client is None:
    st.error("GEMINI_API_KEY is missing. Add it in Render → Environment, then redeploy.")
    st.stop()

APP_PASSWORD = os.environ.get("APP_PASSWORD")
if APP_PASSWORD and not st.session_state.get("authed"):
    st.markdown("### 🔒 Study Buddy")
    pw = st.text_input("Password", type="password")
    if pw and hmac.compare_digest(pw, APP_PASSWORD):
        st.session_state["authed"] = True
        st.rerun()
    elif pw:
        st.error("Wrong password")
    st.stop()

subjects = rag.list_subjects()
if not subjects:
    st.warning("No subjects found. Add PDFs inside `courses/<SUBJECT>/` in your GitHub repo.")
    st.stop()

# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
ss = st.session_state
if "loaded" not in ss:
    _saved = load_state()
    ss["hist"] = _saved.get("hist", {}) if isinstance(_saved.get("hist"), dict) else {}
    for _k, _d in SETTING_KEYS.items():
        ss[_k] = bool(_saved.get("settings", {}).get(_k, _d))
    ss["subject"] = _saved.get("subject")
    ss["loaded"] = True
ss.setdefault("rec_n", 0)
if ss.get("subject") not in subjects:
    ss["subject"] = subjects[0]
if ss.get("subject_pills") not in subjects:
    ss["subject_pills"] = ss["subject"]


def _on_subject_change():
    # pills can be un-selected by tapping twice; keep the old subject in that case
    if ss.get("subject_pills") is None:
        ss["subject_pills"] = ss["subject"]
    else:
        ss["subject"] = ss["subject_pills"]
    save_state()


# --------------------------------------------------------------------------
# Header + subject switcher (one tap, works great on phones)
# --------------------------------------------------------------------------
supports_audio_in_chat = "accept_audio" in inspect.signature(st.chat_input).parameters

voice_clip = None
with st.container(key="header"):
    cols = st.columns([6, 1] if supports_audio_in_chat else [6, 1, 1])
    with cols[0]:
        st.markdown('<p class="app-title">📚 Study Buddy</p>', unsafe_allow_html=True)
        st.markdown('<p class="app-sub">Answers only from your own notes</p>', unsafe_allow_html=True)
    with cols[1]:
        settings_box = st.popover("⚙️", help="Settings")
    if not supports_audio_in_chat:
        with cols[2]:
            with st.popover("🎤", help="Ask by voice"):
                voice_clip = st.audio_input(
                    "Record your question", key=f"rec_{ss['rec_n']}", label_visibility="collapsed"
                )

st.pills(
    "Subject",
    subjects,
    selection_mode="single",
    key="subject_pills",
    on_change=_on_subject_change,
    label_visibility="collapsed",
)
subject = ss["subject"]
hist = ss["hist"].setdefault(subject, [])

with settings_box:
    st.toggle("Use general knowledge if notes don't cover it", key="allow_general", on_change=save_state)
    st.toggle("Show figures & diagrams from notes", key="show_figs", on_change=save_state)
    st.toggle("Show retrieved passages (for checking)", key="debug", on_change=save_state)
    if st.button("🗑️ Clear this chat"):
        ss["hist"][subject] = []
        save_state()
        st.rerun()
    if st.button("🗑️ Clear all chats"):
        ss["hist"] = {}
        save_state()
        st.rerun()
    peek = store.peek(subject)
    if peek is not None:
        st.caption(f"{subject}: {peek.stats['pdfs']} PDFs · {peek.stats['pages']} pages")
    st.caption(f"Model: {MODEL}")

allow_general = ss["allow_general"]
show_figs = ss["show_figs"]
debug = ss["debug"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def fix_latex(t):
    t = re.sub(r"\\\[(.+?)\\\]", lambda m: "$$" + m.group(1) + "$$", t, flags=re.S)
    t = re.sub(r"\\\((.+?)\\\)", lambda m: "$" + m.group(1) + "$", t, flags=re.S)
    return t


def show_image(png, caption):
    try:
        st.image(png, caption=caption, width="stretch")
    except Exception:
        st.image(png, caption=caption, use_container_width=True)


def friendly_error(e):
    code = getattr(e, "code", None)
    if code == 404:
        return (
            f"The AI model `{MODEL}` is not available. In Render → Environment, set "
            "`GEMINI_MODEL` to a current model name from Google AI Studio and redeploy."
        )
    if code == 429:
        return "Gemini's free limit is reached for a moment. Wait about a minute and try again."
    if code in (400, 401, 403):
        return "Gemini rejected the request. Check that GEMINI_API_KEY in Render is correct and active."
    if code in (500, 502, 503, 504):
        return "Gemini is busy right now. Please try again in a few seconds."
    return f"Something went wrong ({type(e).__name__}). Please try again."


def make_query(question, prior):
    """Short follow-ups like 'explain more' borrow words from the previous question."""
    if len(question.split()) < 7:
        prev = [m["content"] for m in prior if m["role"] == "user"]
        if prev:
            return prev[-1] + " " + question
    return question


SYSTEM_STRICT = """You are a study assistant for the subject "{subject}".
Each user message contains NOTES (passages from the student's own PDFs) followed by a QUESTION.

RULES
1. Answer ONLY from the NOTES. Never invent facts, formulas or numbers.
2. Cite facts like [PDF Name | Page N], using the exact PDF name and page from the passage header.
3. If the NOTES only partly cover the question, answer the covered part and say what is missing.
4. If the NOTES do not cover it at all, say so in one sentence and name the closest topics found.
5. For follow-up questions, use the earlier conversation for context.

TEXT FIRST
- Give definitions, formulas, steps, comparisons and tables as TEXT, never as an image.
- When the notes contain a definition, quote it (cleaned up) in a "> " quote block.
- Formulas in LaTeX: $inline$ and $$display$$. Never use \\( \\) or \\[ \\].
- A tiny diagram that fits in a few characters may be an ASCII diagram in a code block.

FIGURES (only when text cannot do the job)
- If the answer truly needs a figure that cannot be written (state diagram, circuit, waveform,
  block diagram, graph) OR a formula that is missing/garbled in the NOTES text, put this tag on
  its own line where the figure belongs:  [[FIGURE: PDF Name | Page N]]
- Use the exact PDF name and page from the passage header. At most 2 tags.
- Never add a tag for something you can fully write as text. Never describe a figure you cannot see.

STYLE (the student reads on a phone)
- Start with a 1-2 line direct answer, then short paragraphs or bullets.
- For "explain / derive / compare" questions, end with "**Key points**" (3-4 bullets).
- Reply in the language of the question."""

SYSTEM_GENERAL_EXTRA = """
EXCEPTION: if the NOTES do not cover something, you may add a final section titled
"**Outside your notes**" with a short general-knowledge answer. Never mix it into the cited part."""

FIG_TAG = re.compile(r"\[\[\s*FIGURE\s*:\s*([^\]|]+?)\s*\|\s*(?:[Pp]ages?\.?\s*)?(\d+)\s*\]\]")
PARTIAL_TAG = re.compile(r"\[\[[^\]]*$")
DIAGRAM_ASK = re.compile(r"diagram|figure|\bfig\b|draw|circuit|waveform|sketch|picture|image|block", re.I)


def strip_tags_live(t):
    return PARTIAL_TAG.sub("", FIG_TAG.sub("", t))


def match_hit(name, page, hits):
    name = re.sub(r"\.pdf$", "", name.strip(), flags=re.I).lower()
    for h in hits:
        if h["page"] == page and h["pdf"].lower() == name:
            return h
    for h in hits:
        if h["page"] == page and (name in h["pdf"].lower() or h["pdf"].lower() in name):
            return h
    return None


def transcribe(audio_bytes):
    resp = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
            "Transcribe the spoken question into clear English text. The speaker may mix "
            "English with Tamil or other Indian languages. Output ONLY the question, nothing else.",
        ],
    )
    return (resp.text or "").strip()


def stream_answer(system, contents):
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.2)
    for attempt in range(3):
        started = False
        try:
            for chunk in client.models.generate_content_stream(
                model=MODEL, contents=contents, config=cfg
            ):
                text = chunk.text
                if text:
                    started = True
                    yield text
            return
        except genai_errors.APIError as e:
            if (not started) and getattr(e, "code", None) in (429, 500, 503) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise


def extract_citations(answer, hits):
    """Citations the model wrote that really match a retrieved passage."""
    found, seen = [], set()
    for name, page in re.findall(r"\[([^\[\]|]+?)\s*\|\s*(?:[Pp]ages?\.?\s*)?(\d+)", answer):
        hit = match_hit(name, int(page), hits)
        if hit and (hit["pdf"], hit["page"]) not in seen:
            seen.add((hit["pdf"], hit["page"]))
            found.append({"pdf": hit["pdf"], "page": hit["page"], "path": hit["path"]})
    return found


def show_extras(entry):
    if show_figs and entry.get("figs"):
        shown = 0
        terms = tuple(sorted(entry.get("terms", [])))
        for f in entry["figs"]:
            if shown >= 3 or not os.path.exists(f["path"]):
                continue
            for img in get_figs(f["path"], f["page"], terms):
                if shown >= 3:
                    break
                show_image(img["png"], img["caption"] or f"{f['pdf']} · page {f['page']}")
                shown += 1
    if entry.get("cites"):
        with st.expander("📚 Sources"):
            for c in entry["cites"]:
                st.markdown(f"- **{c['pdf']}**, page {c['page']}")
    if debug and entry.get("debug"):
        with st.expander("🔬 Retrieved passages"):
            for h in entry["debug"]:
                st.markdown(f"**{h['pdf']} · p.{h['page']}** · score {h['score']}")
                st.caption(h["text"])


def parse_chat_value(val):
    if val is None:
        return None, None
    if isinstance(val, str):
        return val, None
    text = getattr(val, "text", None)
    audio = getattr(val, "audio", None)
    if text is None and hasattr(val, "get"):
        text, audio = val.get("text"), val.get("audio")
    return text, audio


def run_turn(question):
    prior = list(hist)
    hist.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status(f"🔎 Searching {subject} notes…", expanded=False)
        try:
            if store.peek(subject) is None:
                status.update(label=f"📖 Reading {subject} notes (first time only)…")
            idx = store.get(subject)
            hits = idx.search(make_query(question, prior), k=6)
            if not hits:
                hits = idx.search(make_query(question, prior), k=8, min_score=0.01)
        except Exception as e:
            status.update(label="❌ Couldn't read the notes", state="error")
            msg = f"Couldn't read the {subject} PDFs ({type(e).__name__})."
            st.error(msg)
            hist.append({"role": "assistant", "content": msg})
            return

        if hits:
            n_pdf = len({h["pdf"] for h in hits})
            status.update(
                label=f"📖 Found {len(hits)} passages in {n_pdf} PDF{'s' if n_pdf > 1 else ''}",
                state="complete",
            )
        else:
            status.update(label="🤷 Nothing matching in your notes", state="complete")
            if not allow_general:
                msg = (
                    f"I couldn't find this in your **{subject}** notes. "
                    "Try different keywords (for example the exact term used in class), "
                    "or turn on *general knowledge* in Settings."
                )
                st.markdown(msg)
                hist.append({"role": "assistant", "content": msg})
                save_state()
                return

        notes = "\n\n---\n\n".join(
            f"[{h['pdf']} | Page {h['page']}]\n{h['text']}" for h in hits
        ) or "(no relevant passages were found)"
        contents = []
        for m in prior[-8:]:
            role = "user" if m["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part(text=f"NOTES:\n\n{notes}\n\n=====\nQUESTION: {question}")],
            )
        )
        system = SYSTEM_STRICT.format(subject=subject) + (SYSTEM_GENERAL_EXTRA if allow_general else "")

        box = st.empty()
        box.markdown('<div class="dots"><span></span><span></span><span></span></div>', unsafe_allow_html=True)
        acc = ""
        try:
            for piece in stream_answer(system, contents):
                acc += piece
                box.markdown(strip_tags_live(acc) + " ▌")
        except Exception as e:
            err = friendly_error(e)
            if acc:
                box.markdown(fix_latex(strip_tags_live(acc)))
            else:
                box.empty()
            st.error(err)
            if not acc:
                hist.pop()  # let the student re-ask without a dangling question
                return
            acc += f"\n\n_(Answer interrupted: {err})_"

        tags = FIG_TAG.findall(acc)
        final = fix_latex(FIG_TAG.sub("", acc)).strip()
        box.markdown(final)

        cites = extract_citations(final, hits)
        figs, seen = [], set()
        for name, page in tags:
            h = match_hit(name, int(page), hits)
            if h and (h["pdf"], h["page"]) not in seen:
                seen.add((h["pdf"], h["page"]))
                figs.append({"pdf": h["pdf"], "page": h["page"], "path": h["path"]})
        if not figs and DIAGRAM_ASK.search(question):  # student explicitly asked for a diagram
            figs = [dict(c) for c in cites[:2]]
        entry = {
            "role": "assistant",
            "content": final,
            "cites": cites,
            "figs": figs[:2],
            "terms": sorted(rag.query_terms(question)),
            "debug": [
                {"pdf": h["pdf"], "page": h["page"], "score": h["score"], "text": h["text"][:300]}
                for h in hits
            ],
        }
        hist.append(entry)
        save_state()
        if figs and show_figs:
            with st.spinner("Cropping the figure…"):
                show_extras(entry)
        else:
            show_extras(entry)


# --------------------------------------------------------------------------
# Chat history
# --------------------------------------------------------------------------
if not hist:
    st.markdown(
        f"<div style='opacity:.7;padding:1.2rem .2rem'>Ask anything from your "
        f"<b>{subject}</b> notes. Type below or tap the 🎤.</div>",
        unsafe_allow_html=True,
    )

for m in hist:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_extras(m)

# --------------------------------------------------------------------------
# Input (text and voice)
# --------------------------------------------------------------------------
if supports_audio_in_chat:
    chat_val = st.chat_input(f"Ask about {subject}…", accept_audio=True, key="chat_box")
else:
    chat_val = st.chat_input(f"Ask about {subject}…", key="chat_box")

text_in, audio_in = parse_chat_value(chat_val)
if audio_in is None and voice_clip is not None:
    audio_in = voice_clip
    ss["rec_n"] += 1  # resets the recorder for next time

question = (text_in or "").strip()
if not question and audio_in is not None:
    try:
        with st.spinner("🎧 Listening…"):
            raw = audio_in.getvalue() if hasattr(audio_in, "getvalue") else audio_in.read()
            question = transcribe(raw)
        if not question:
            st.warning("I couldn't hear that clearly. Please try again.")
    except Exception as e:
        st.error(friendly_error(e))
        question = ""

if question:
    run_turn(question[:1500])
