import hmac
import inspect
import json
import os
import re
import threading
import time
import urllib.request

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


@st.cache_data(show_spinner=False, max_entries=96)
def get_fig_descs(path, page_no, terms, fallback):
    return rag.pick_figures(path, page_no, set(terms), fallback=fallback)


@st.cache_data(show_spinner=False, max_entries=48)
def get_crop(path, page_no, box):
    return rag.render_clip(path, page_no, box)


# --------------------------------------------------------------------------
# Saved chats + settings
#   - If UPSTASH_REDIS_REST_URL / UPSTASH_REDIS_REST_TOKEN are set in Render, chats are
#     stored online (permanent, survives Render sleeping and redeploys).
#   - Otherwise they go to a file on the server, which Render's free plan erases.
# --------------------------------------------------------------------------
UP_URL = (os.environ.get("UPSTASH_REDIS_REST_URL") or "").rstrip("/")
UP_TOKEN = os.environ.get("UPSTASH_REDIS_REST_TOKEN") or ""
USE_CLOUD = bool(UP_URL and UP_TOKEN)
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(rag.BASE_DIR, "data"))
STATE_FILE = os.path.join(DATA_DIR, "state.json")
SETTING_KEYS = {"allow_general": False, "show_figs": True, "debug": False, "smart_search": True}
MAX_STORED = 3000   # messages kept online per subject (about 1500 questions, many months)
LOAD_RECENT = 40    # messages shown when the app opens
LOAD_MORE = 200     # messages added each time "Load older" is tapped
FILE_KEEP = 200     # file fallback keeps fewer
K_SETTINGS = "studybuddy:settings"


def K_HIST(subject):
    return f"studybuddy:h:{subject}"


def _up_pipeline(cmds):
    """Send several Redis commands to Upstash in one request."""
    req = urllib.request.Request(
        UP_URL + "/pipeline",
        data=json.dumps(cmds).encode("utf-8"),
        headers={"Authorization": f"Bearer {UP_TOKEN}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=8) as r:
        body = json.loads(r.read().decode("utf-8"))
    out = []
    for item in body:
        if isinstance(item, dict) and item.get("error"):
            raise RuntimeError(item["error"])
        out.append(item.get("result") if isinstance(item, dict) else item)
    return out


def load_state(subjects):
    """Returns (state_dict, backend) where backend is 'cloud' or 'file'."""
    if USE_CLOUD:
        try:
            cmds = [["GET", K_SETTINGS]] + [["LRANGE", K_HIST(s), -LOAD_RECENT, -1] for s in subjects]
            res = _up_pipeline(cmds)
            meta = json.loads(res[0]) if res[0] else {}
            hist = {s: [json.loads(x) for x in (r or [])] for s, r in zip(subjects, res[1:])}
            return {"hist": hist, "settings": meta.get("settings", {}), "subject": meta.get("subject")}, "cloud"
        except Exception:
            pass
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data, "file"
    except Exception:
        pass
    return {}, ("cloud" if USE_CLOUD else "file")


def save_state():
    """Online: only NEW messages are appended (small, fast, nothing is overwritten)."""
    ss_ = st.session_state
    subj = ss_.get("subject")
    settings = {k: bool(ss_.get(k, d)) for k, d in SETTING_KEYS.items()}
    ok = True
    if USE_CLOUD:
        try:
            cmds = [["SET", K_SETTINGS, json.dumps({"settings": settings, "subject": subj})]]
            h = ss_["hist"].get(subj, []) if subj else []
            n = ss_["saved_n"].get(subj, 0) if subj else 0
            if subj and len(h) > n:
                cmds.append(["RPUSH", K_HIST(subj)] + [json.dumps(e, ensure_ascii=False) for e in h[n:]])
                cmds.append(["LTRIM", K_HIST(subj), -MAX_STORED, -1])
            _up_pipeline(cmds)
            if subj:
                ss_["saved_n"][subj] = len(h)
        except Exception:
            ok = False
    if not USE_CLOUD or not ok:
        try:
            data = {
                "hist": {k: v[-FILE_KEEP:] for k, v in ss_["hist"].items()},
                "settings": settings,
                "subject": subj,
            }
            os.makedirs(DATA_DIR, exist_ok=True)
            tmp = STATE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, STATE_FILE)
        except Exception:
            ok = ok and not USE_CLOUD
    ss_["save_ok"] = ok


def clear_history(targets):
    ss_ = st.session_state
    for s in targets:
        ss_["hist"][s] = []
        ss_["saved_n"][s] = 0
        ss_["no_more"][s] = True
    if USE_CLOUD:
        try:
            _up_pipeline([["DEL", K_HIST(s)] for s in targets])
        except Exception:
            ss_["save_ok"] = False
    save_state()


def load_older(subject_):
    """Fetch the next older messages from the online store; returns how many were added."""
    ss_ = st.session_state
    h = ss_["hist"][subject_]
    have = len(h)
    res = _up_pipeline([["LRANGE", K_HIST(subject_), -(have + LOAD_MORE), -(have + 1)]])
    older = [json.loads(x) for x in (res[0] or [])]
    h[:0] = older
    ss_["saved_n"][subject_] = ss_["saved_n"].get(subject_, 0) + len(older)
    if len(older) < LOAD_MORE:
        ss_["no_more"][subject_] = True
    return len(older)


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
    _saved, _backend = load_state(subjects)
    ss["hist"] = _saved.get("hist", {}) if isinstance(_saved.get("hist"), dict) else {}
    for _k, _d in SETTING_KEYS.items():
        ss[_k] = bool(_saved.get("settings", {}).get(_k, _d))
    ss["subject"] = _saved.get("subject")
    ss["backend"] = _backend
    ss["saved_n"] = {k: len(v) for k, v in ss["hist"].items()}
    ss["no_more"] = {}
    ss["loaded"] = True
ss.setdefault("rec_n", 0)
if ss.get("subject") not in subjects:
    ss["subject"] = subjects[0]
if ss.get("subject_pills") not in subjects:
    ss["subject_pills"] = ss["subject"]


def _on_subject_change():
    if ss.get("subject_pills") is None:  # tapping the active pill again un-selects it
        ss["subject_pills"] = ss["subject"]
    else:
        ss["subject"] = ss["subject_pills"]
    save_state()


# --------------------------------------------------------------------------
# Header + subject switcher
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
    st.toggle("Smart search (understands short forms & synonyms)", key="smart_search", on_change=save_state)
    st.toggle("Show figures & diagrams from notes", key="show_figs", on_change=save_state)
    st.toggle("Use general knowledge if notes don't cover it", key="allow_general", on_change=save_state)
    st.toggle("Show how the answer was found (for checking)", key="debug", on_change=save_state)
    if st.button("🗑️ Clear this chat"):
        clear_history([subject])
        st.rerun()
    if st.button("🗑️ Clear all chats"):
        clear_history(list(subjects))
        st.rerun()
    peek = store.peek(subject)
    if peek is not None:
        st.caption(f"{subject}: {peek.stats['pdfs']} PDFs · {peek.stats['pages']} pages")
    if ss.get("backend") == "cloud" and ss.get("save_ok", True):
        st.caption("☁️ History is saved online")
    elif ss.get("backend") == "cloud":
        st.caption("⚠️ Couldn't reach the online history store just now")
    else:
        st.caption("⚠️ History is only on the server and is erased when Render sleeps or redeploys")
    st.caption(f"Model: {MODEL}")

allow_general = ss["allow_general"]
show_figs = ss["show_figs"]
debug = ss["debug"]
smart_search = ss["smart_search"]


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


SYSTEM_STRICT = """You are a study assistant for the subject "{subject}".
Each user message has NOTES (whole pages from the student's own PDFs), a RETRIEVAL CHECK and a QUESTION.
The student must be able to TRUST you, so accuracy matters more than sounding helpful.

RULES
1. Use ONLY the NOTES. Never invent or "fill in" facts, formulas, numbers or list items.
2. First decide whether the NOTES really explain the topic that was asked.
   - If they only mention it in passing, or explain a DIFFERENT but related topic, say so in the
     first sentence (for example: "Your notes don't have a section on X; they cover Y.") and then
     give only what the notes actually say. Never present a related topic as if it were the answer.
   - If the RETRIEVAL CHECK says the phrase does not appear, be especially careful.
3. Be COMPLETE: when asked for a list, steps, types, or "N things", collect ALL items from every
   page given (a list can continue on the next page). If you find fewer than asked, say how many
   you found and which are missing.
4. Cite after each fact like [S1 | Page 12]: S-number and page come from the passage header.
   Put citations after the sentence, never inside a quote block.

TEXT FIRST
- Give definitions, formulas, steps, comparisons and tables as TEXT, never as an image.
- Put each definition from the notes (cleaned up) in its own "> " quote block, followed by a blank line.
- Formulas in LaTeX: $inline$ and $$display$$.
- A tiny diagram that fits in a few characters may be an ASCII diagram in a code block.

FIGURES (only when text cannot do the job)
- If the answer truly needs a figure that cannot be written (state diagram, circuit, waveform,
  block diagram, graph) OR a formula that is missing/garbled in the NOTES text, put this tag on
  its own line where the figure belongs:  [[FIGURE: S1 | Page N]]
- At most 2 tags. Never describe a figure you cannot see.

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


def match_page(name, page, pages, legend):
    """Find the retrieved page a citation like 'S2 | Page 12' points to."""
    name = name.strip()
    m = re.fullmatch(r"[Ss](\d+)", name)
    pdf = legend[int(m.group(1)) - 1] if m and 0 < int(m.group(1)) <= len(legend) else None
    for p in pages:
        if p["page"] != page:
            continue
        if pdf is not None and p["pdf"] == pdf:
            return p
        if pdf is None and (name.lower() in p["pdf"].lower() or p["pdf"].lower() in name.lower()):
            return p
    return None


def extract_citations(answer, pages, legend):
    found, seen = [], set()
    for name, page in re.findall(r"\[([^\[\]|]+?)\s*\|\s*(?:[Pp]ages?\.?\s*)?(\d+)", answer):
        p = match_page(name, int(page), pages, legend)
        if p and (p["pdf"], p["page"]) not in seen:
            seen.add((p["pdf"], p["page"]))
            found.append({"sid": p["sid"], "pdf": p["pdf"], "page": p["page"], "path": p["path"]})
    return found


def build_queries(question, prior):
    """Original question (+ previous one for short follow-ups) and an optional keyword expansion."""
    q1 = question
    prev = next((m["content"] for m in reversed(prior) if m["role"] == "user"), "")
    if prev and len(question.split()) < 7:
        q1 = prev + " " + question
    queries = [(q1, 1.0)]
    if smart_search:
        try:
            ctx = f'Previous question: "{prev}"\n' if prev and len(question.split()) < 7 else ""
            prompt = (
                f"Subject: {subject}\n{ctx}Student question: \"{question}\"\n\n"
                "Write ONE line of 8-15 search keywords that would appear in textbook or lecture "
                "notes answering this. Expand abbreviations, add synonyms and closely related "
                "technical terms. Output only the keywords separated by spaces."
            )
            r = client.models.generate_content(
                model=MODEL, contents=prompt, config=types.GenerateContentConfig(temperature=0)
            )
            kw = (r.text or "").strip().replace("\n", " ")[:300]
            if kw:
                queries.append((kw, 0.85))
        except Exception:
            pass  # smart search is a bonus, never a blocker
    return queries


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


def short_name(name, n=34):
    name = re.sub(r"[_\s]*compressed$", "", name, flags=re.I).strip()
    return name if len(name) <= n else name[: n - 1].rstrip() + "…"


def show_extras(entry):
    if show_figs:
        for f in entry.get("figs", []):
            if not f.get("box") or not os.path.exists(f["path"]):
                continue
            png = get_crop(f["path"], f["page"], tuple(f["box"]))
            if png:
                show_image(png, f.get("caption") or f"{f['sid']} · page {f['page']}")
    cites = entry.get("cites") or []
    if cites:
        parts = []
        for sid in dict.fromkeys(c["sid"] for c in cites):
            pgs = sorted({c["page"] for c in cites if c["sid"] == sid})
            name = next(c["pdf"] for c in cites if c["sid"] == sid)
            parts.append(f"**{sid}** {short_name(name)} (p. {', '.join(map(str, pgs))})")
        st.caption("  ·  ".join(parts))
    if debug and entry.get("debug"):
        with st.expander("🔬 How this answer was found"):
            if entry.get("queries"):
                st.markdown("**Searched for:** " + " | ".join(entry["queries"]))
            if entry.get("check"):
                st.markdown(entry["check"])
            for h in entry["debug"]:
                tag = " (neighbour page)" if h.get("context") else ""
                st.markdown(f"**{h['sid']} · p.{h['page']}**{tag} · score {h['score']}")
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
    hist.append({"role": "user", "content": question, "ts": int(time.time())})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status("🧠 Understanding your question…", expanded=False)
        try:
            queries = build_queries(question, prior)
            if store.peek(subject) is None:
                status.update(label=f"📖 Reading {subject} notes (first time only)…")
            else:
                status.update(label=f"🔎 Searching {subject} notes…")
            idx = store.get(subject)
            pages = idx.search_pages(queries, n_pages=5)
            if not pages:
                pages = idx.search_pages(queries, n_pages=6, min_score=0.01)
        except Exception as e:
            status.update(label="❌ Couldn't read the notes", state="error")
            msg = f"Couldn't read the {subject} PDFs ({type(e).__name__})."
            st.error(msg)
            hist.append({"role": "assistant", "content": msg})
            return

        legend = []
        for p in pages:
            if p["pdf"] not in legend:
                legend.append(p["pdf"])
            p["sid"] = f"S{legend.index(p['pdf']) + 1}"

        if pages:
            n_main = sum(1 for p in pages if not p["context"])
            status.update(
                label=f"📖 Found {n_main} relevant pages in {len(legend)} PDF{'s' if len(legend) > 1 else ''}",
                state="complete",
            )
        else:
            status.update(label="🤷 Nothing matching in your notes", state="complete")
            if not allow_general:
                msg = (
                    f"I couldn't find this in your **{subject}** notes. "
                    "Try different keywords (for example the exact term used in class), "
                    "or turn on *general knowledge* in ⚙️ Settings."
                )
                st.markdown(msg)
                hist.append({"role": "assistant", "content": msg})
                save_state()
                return

        phrase, found = idx.coverage(question, pages)
        if found is None:
            check = ""
        elif found:
            where = ", ".join(f"{p['sid']} p.{p['page']}" for p in found[:8])
            check = f'RETRIEVAL CHECK: the phrase "{phrase}" appears on: {where}.'
        else:
            check = (
                f'RETRIEVAL CHECK: the phrase "{phrase}" does NOT appear in any page below, '
                "so these pages are only related material. Say so honestly."
            )

        sources_line = "SOURCES: " + "; ".join(f"S{i} = {n}" for i, n in enumerate(legend, 1))
        notes = "\n\n---\n\n".join(
            f"[{p['sid']} | Page {p['page']}]" + (" (adjacent page, for context)" if p["context"] else "")
            + f"\n{p['text']}"
            for p in pages
        ) or "(no relevant pages were found)"
        contents = []
        for m in prior[-8:]:
            role = "user" if m["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=f"{sources_line}\n\nNOTES:\n\n{notes}\n\n=====\n{check}\nQUESTION: {question}"
                    )
                ],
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

        cites = extract_citations(final, pages, legend)

        # Figures: any retrieved page whose figure matches the question is shown automatically
        terms = tuple(sorted(rag.query_terms(question)))
        explicit = bool(DIAGRAM_ASK.search(question))
        cands, seen = [], set()

        def add(p, fallback):
            key = (p["pdf"], p["page"])
            if key not in seen:
                seen.add(key)
                cands.append((p, fallback))

        for name, pg in tags:
            p = match_page(name, int(pg), pages, legend)
            if p:
                add(p, True)
        for c in cites:
            add(c, explicit)
        for p in pages:
            if not p["context"]:
                add(p, explicit)

        figs = []
        with st.spinner("🖼️ Checking for figures…"):
            for p, fallback in cands[:6]:
                if len(figs) >= 3:
                    break
                for d in get_fig_descs(p["path"], p["page"], terms, fallback):
                    figs.append(
                        {
                            "sid": p["sid"], "pdf": p["pdf"], "page": p["page"], "path": p["path"],
                            "box": d["box"], "caption": d["caption"],
                        }
                    )
                    if len(figs) >= 3:
                        break

        entry = {
            "role": "assistant",
            "content": final,
            "ts": int(time.time()),
            "legend": legend,
            "cites": cites,
            "figs": figs,
            "check": check,
            "queries": [q for q, _ in queries],
            "debug": [
                {
                    "sid": p["sid"], "page": p["page"], "score": p["score"],
                    "context": p["context"], "text": p["text"][:140],
                }
                for p in pages
            ],
        }
        hist.append(entry)
        save_state()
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

if ss.get("backend") == "cloud" and len(hist) >= LOAD_RECENT and not ss["no_more"].get(subject):
    if st.button("⬆️ Load older messages"):
        try:
            if load_older(subject) == 0:
                st.toast("No older messages")
        except Exception:
            st.toast("Couldn't load older messages right now")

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
