import inspect
import os
import re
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


@st.cache_data(show_spinner=False, max_entries=64)
def render_visual(path, page_no):
    return rag.render_visual_page(path, page_no)


store = get_store()
client = get_client()

if client is None:
    st.error("GEMINI_API_KEY is missing. Add it in Render → Environment, then redeploy.")
    st.stop()

subjects = rag.list_subjects()
if not subjects:
    st.warning("No subjects found. Add PDFs inside `courses/<SUBJECT>/` in your GitHub repo.")
    st.stop()

# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("hist", {})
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


# --------------------------------------------------------------------------
# Header + subject switcher (one tap, works great on phones)
# --------------------------------------------------------------------------
supports_audio_in_chat = "accept_audio" in inspect.signature(st.chat_input).parameters

head_l, head_r = st.columns([5, 1], vertical_alignment="center")
with head_l:
    st.markdown('<p class="app-title">📚 Study Buddy</p>', unsafe_allow_html=True)
    st.markdown('<p class="app-sub">Answers only from your own notes</p>', unsafe_allow_html=True)

voice_clip = None
if not supports_audio_in_chat:
    with head_r:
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

# --------------------------------------------------------------------------
# Sidebar: settings + index info
# --------------------------------------------------------------------------
with st.sidebar:
    st.subheader("⚙️ Settings")
    allow_general = st.toggle(
        "Use general knowledge if notes don't cover it", value=False, key="allow_general"
    )
    show_visuals = st.toggle("Show diagrams from notes", value=True, key="show_visuals")
    debug = st.toggle("Show retrieved passages", value=False, key="debug")
    if st.button("🗑️ Clear this chat"):
        ss["hist"][subject] = []
        st.rerun()
    st.divider()
    peek = store.peek(subject)
    if peek is not None:
        s = peek.stats
        st.caption(f"**{subject}**: {s['pdfs']} PDFs · {s['pages']} pages · {s['chunks']} passages")
        if s["empty_pages"]:
            with st.expander("⚠️ Pages with no readable text"):
                st.caption("These look scanned (images only), so they can't be searched:")
                for name, n in s["empty_pages"].items():
                    st.write(f"- {name}: {n} pages")
        for err in s["errors"]:
            st.caption(f"❌ {err}")
    else:
        st.caption(f"{subject}: preparing index…")
    st.caption(f"Model: `{MODEL}`")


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
2. Cite every fact like [PDF Name | Page N], using the exact PDF name and page from the passage header.
3. If the NOTES only partly cover the question, answer the covered part and say clearly what is missing.
4. If the NOTES do not cover it at all, say so in one sentence and name the closest topics you did find.
5. For follow-up questions, use the earlier conversation for context.

STYLE (the student reads on a phone)
- Start with a 1-2 line direct answer or definition, then explain in short paragraphs or bullets.
- Math in LaTeX: $inline$ and $$display$$. Never use \\( \\) or \\[ \\].
- Use a short ASCII diagram in a code block when it clearly helps.
- For "explain/derive/compare" questions, end with "**Key points**" (3-4 bullets).
- Reply in the language of the question."""

SYSTEM_GENERAL_EXTRA = """
EXCEPTION: if the NOTES do not cover something, you may add a final section titled
"**Outside your notes**" with a short general-knowledge answer. Never mix it into the cited part."""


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
    valid = {}
    for h in hits:
        valid[(h["pdf"].lower(), h["page"])] = h
    found, seen = [], set()
    for name, page in re.findall(r"\[([^\[\]|]+?)\s*\|\s*(?:[Pp]ages?\.?\s*)?(\d+)", answer):
        name = re.sub(r"\.pdf$", "", name.strip(), flags=re.I).lower()
        page = int(page)
        hit = valid.get((name, page))
        if hit is None:
            for (n, p), h in valid.items():
                if p == page and (name in n or n in name):
                    hit = h
                    break
        if hit and (hit["pdf"], hit["page"]) not in seen:
            seen.add((hit["pdf"], hit["page"]))
            found.append({"pdf": hit["pdf"], "page": hit["page"], "path": hit["path"]})
    return found


def show_extras(entry):
    for v in entry.get("visuals", []):
        png = render_visual(v["path"], v["page"])
        if png:
            show_image(png, f"{v['pdf']} · page {v['page']}")
    if entry.get("cites"):
        with st.expander("📚 Sources"):
            for c in entry["cites"]:
                st.markdown(f"- **{c['pdf']}**, page {c['page']}")
    if entry.get("debug"):
        with st.expander("🔬 Retrieved passages"):
            for h in entry["debug"]:
                st.markdown(f"**{h['pdf']} · p.{h['page']}** · score {h['score']}")
                st.caption(h["text"][:300] + ("…" if len(h["text"]) > 300 else ""))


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
                box.markdown(acc + " ▌")
        except Exception as e:
            err = friendly_error(e)
            if acc:
                box.markdown(fix_latex(acc))
            else:
                box.empty()
            st.error(err)
            if not acc:
                hist.pop()  # let the student re-ask without a dangling question
                return
            acc += f"\n\n_(Answer interrupted: {err})_"

        final = fix_latex(acc).strip()
        box.markdown(final)

        cites = extract_citations(final, hits)
        visuals = []
        if show_visuals:
            for c in cites:
                if len(visuals) >= 3:
                    break
                if render_visual(c["path"], c["page"]):
                    visuals.append(c)
        entry = {
            "role": "assistant",
            "content": final,
            "cites": cites,
            "visuals": visuals,
            "debug": [{k: h[k] for k in ("pdf", "page", "score", "text")} for h in hits] if debug else None,
        }
        hist.append(entry)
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
