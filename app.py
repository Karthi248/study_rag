import os
import glob
import fitz  # PyMuPDF
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import types

api_key = os.environ.get("GEMINI_API_KEY", "").strip()
client = genai.Client(api_key=api_key)

st.set_page_config(page_title="Personal Study Assistant", page_icon="📚", layout="centered")

SUBJECTS = sorted([d for d in os.listdir("courses") if os.path.isdir(os.path.join("courses", d))])
if not SUBJECTS:
    st.error("No subject folders found inside courses/.")
    st.stop()

for sub in SUBJECTS:
    if f"hist_{sub}" not in st.session_state:
        st.session_state[f"hist_{sub}"] = []

if "active_subject" not in st.session_state or st.session_state.active_subject not in SUBJECTS:
    st.session_state.active_subject = SUBJECTS[0]

# Left Sidebar
with st.sidebar:
    st.header("📚 Subjects")
    selected_subject = st.radio(
        "Select Subject:",
        SUBJECTS,
        index=SUBJECTS.index(st.session_state.active_subject),
        label_visibility="collapsed"
    )
    st.session_state.active_subject = selected_subject

    st.divider()
    st.caption(f"Messages in {selected_subject}: {len(st.session_state[f'hist_{selected_subject}'])}")
    if st.button("🗑️ Clear Current Chat", use_container_width=True):
        st.session_state[f"hist_{selected_subject}"] = []
        if f"chat_{selected_subject}" in st.session_state:
            del st.session_state[f"chat_{selected_subject}"]
        st.rerun()

st.title(f"📖 {selected_subject}")

# Render Saved History IMMEDIATELY so the screen is never blank
for msg in st.session_state[f"hist_{selected_subject}"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for img in msg.get("images", []):
            st.image(img["bytes"], caption=img["caption"], use_container_width=True)

# Render Bottom Chat Box IMMEDIATELY before loading anything
prompt = st.chat_input(f"Ask a topic or question in {selected_subject}...")

# Ultra-Fast PDF Text Reader (No heavy get_drawings() call!)
@st.cache_resource(show_spinner=False)
def get_subject_index(subject: str):
    records = []
    for pdf_path in sorted(glob.glob(f"courses/{subject}/**/*.pdf", recursive=True)):
        filename = os.path.basename(pdf_path)
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text") or ""
            has_images = len(page.get_images()) > 0

            for i in range(0, len(text), 2000):
                snippet = text[i:i+2000].strip()
                if len(snippet) > 40:
                    records.append({
                        "pdf_path": pdf_path,
                        "filename": filename,
                        "page": page_num + 1,
                        "has_images": has_images,
                        "text": f"[{subject} | {filename} | Page {page_num + 1}]\n{snippet}"
                    })
        doc.close()

    if not records:
        return [], None, None

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([r["text"] for r in records])
    return records, vectorizer, matrix

@st.cache_data(show_spinner=False)
def render_pdf_page(pdf_path: str, page_num: int) -> bytes:
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=150)
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes

if prompt:
    st.session_state[f"hist_{selected_subject}"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    records, vectorizer, matrix = get_subject_index(selected_subject)
    current_turn_pages = []

    def search_subject_notes(query: str) -> str:
        """Search ONLY the currently selected subject's PDFs for topics, formulas, diagrams, and definitions."""
        if not records or vectorizer is None:
            return f"No PDFs found in {selected_subject}."

        q_vec = vectorizer.transform([query])
        scores = cosine_similarity(q_vec, matrix).flatten()
        top_idx = scores.argsort()[-5:][::-1]

        seen_pages = {(p["pdf_path"], p["page"]) for p in current_turn_pages}
        for idx in top_idx:
            if scores[idx] <= 0:
                continue
            rec = records[idx]
            page_key = (rec["pdf_path"], rec["page"])
            if rec["has_images"] and page_key not in seen_pages and len(current_turn_pages) < 2:
                seen_pages.add(page_key)
                current_turn_pages.append({
                    "caption": f"{rec['filename']} — Page {rec['page']}",
                    "pdf_path": rec["pdf_path"],
                    "page": rec["page"]
                })

        return "\n---\n".join(records[i]["text"] for i in top_idx)

    system_prompt = """
You are a helpful fourth-semester engineering personal study assistant.
1. ALWAYS call `search_subject_notes` before answering any question or topic.
2. Base your answer and definitions strictly on the retrieved course books/notes (citing [PDF Name | Page]), and add a clear, brief intuition or step-by-step example when helpful.
3. Format all equations and mathematical formulas cleanly using LaTeX ($...$ for inline, $$...$$ for block formulas).
4. Whenever explaining state machines (TOC), circuits/waveforms (ADC), trees/graphs (DAA), or architectures/pipelines (CA/SPOS), draw a clean ASCII diagram in a code block alongside your explanation.
5. If the user types a broad topic name, list all subtopics, formulas, and key points covered under that topic in the notes.
6. If a topic is missing from the notes, state clearly that it is not covered in the uploaded PDFs.
"""

    if f"chat_{selected_subject}" not in st.session_state:
        st.session_state[f"chat_{selected_subject}"] = client.chats.create(
            model="gemini-2.5-flash",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[search_subject_notes],
                temperature=0.2,
            )
        )

    with st.chat_message("assistant"):
        with st.spinner(f"Searching {selected_subject} books..."):
            response = st.session_state[f"chat_{selected_subject}"].send_message(prompt)
            answer_text = response.text or "No response generated."
            st.markdown(answer_text)

            rendered_imgs = []
            for p_info in current_turn_pages:
                img_bytes = render_pdf_page(p_info["pdf_path"], p_info["page"])
                st.image(img_bytes, caption=p_info["caption"], use_container_width=True)
                rendered_imgs.append({"bytes": img_bytes, "caption": p_info["caption"]})

    st.session_state[f"hist_{selected_subject}"].append({
        "role": "assistant",
        "content": answer_text,
        "images": rendered_imgs
    })
    
