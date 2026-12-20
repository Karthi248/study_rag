import os
import glob
import time
import pickle
import fitz  # PyMuPDF
import numpy as np
import streamlit as st
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", "").strip())

st.set_page_config(page_title="Personal Study RAG", page_icon="📚", layout="centered")
st.title("📚 Personal Study Assistant")

SUBJECTS = sorted([d for d in os.listdir("courses") if os.path.isdir(os.path.join("courses", d))])

# 1. Index ONLY the selected subject on demand (opens in 1 second + shows live progress!)
@st.cache_resource(show_spinner=False)
def get_subject_index(subject):
    index_file = f"index_{subject}.pkl"
    if os.path.exists(index_file):
        with open(index_file, "rb") as f:
            return pickle.load(f)

    records = []
    pdf_files = glob.glob(f"courses/{subject}/**/*.pdf", recursive=True)
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text") or ""
            has_images = len(page.get_images()) > 0 or len(page.get_drawings()) > 15

            for i in range(0, len(text), 1500):
                snippet = text[i:i+1500].strip()
                if len(snippet) > 40:
                    records.append({
                        "subject": subject,
                        "pdf_path": pdf_path,
                        "filename": filename,
                        "page": page_num + 1,
                        "has_images": has_images,
                        "text": f"[{subject} | {filename} | Page {page_num + 1}]\n{snippet}"
                    })
        doc.close()

    if not records:
        return [], np.array([])

    all_vectors = []
    texts = [r["text"] for r in records]
    batch_size = 100
    total_batches = (len(texts) + batch_size - 1) // batch_size

    progress_bar = st.progress(0, text=f"Indexing {subject} (0/{total_batches} batches)...")

    for b_idx, i in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[i:i+batch_size]
        while True:
            try:
                res = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch
                )
                all_vectors.extend([e.values for e in res.embeddings])
                progress_bar.progress(b_idx / total_batches, text=f"Indexing {subject} ({b_idx}/{total_batches} batches)...")
                time.sleep(2)
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    progress_bar.progress(b_idx / total_batches, text=f"Free tier cooldown for {subject}, resuming in 15s...")
                    time.sleep(15)
                else:
                    raise e

    progress_bar.empty()
    data = (records, np.array(all_vectors))
    with open(index_file, "wb") as f:
        pickle.dump(data, f)
    return data

# 2. Separate Chat Session & History per Subject
if "chats" not in st.session_state:
    st.session_state.chats = {}
if "histories" not in st.session_state:
    st.session_state.histories = {sub: [] for sub in SUBJECTS}
if "active_subject" not in st.session_state:
    st.session_state.active_subject = SUBJECTS[0]

col1, col2 = st.columns([3, 1])
with col1:
    selected_subject = st.selectbox(
        "Choose Subject Chat:",
        SUBJECTS,
        index=SUBJECTS.index(st.session_state.active_subject)
    )
    st.session_state.active_subject = selected_subject
with col2:
    st.write("")
    if st.button("Clear Chat"):
        st.session_state.histories[selected_subject] = []
        if selected_subject in st.session_state.chats:
            del st.session_state.chats[selected_subject]
        st.rerun()

# Loads ONLY the chosen subject (takes ~10-20s once, then instant!)
records, vectors = get_subject_index(selected_subject)

if "turn_images" not in st.session_state:
    st.session_state.turn_images = []

# 3. Retrieval Tool locked strictly to the active subject
def search_subject_notes(query: str) -> str:
    """Search ONLY the currently selected subject's PDFs for topics, formulas, diagrams, and definitions."""
    if len(records) == 0:
        return f"No PDFs found in the {selected_subject} folder."

    q_vec = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query
    ).embeddings[0].values

    scores = np.dot(vectors, q_vec)
    top_idx = np.argsort(scores)[-5:][::-1]

    seen_pages = set()
    for idx in top_idx:
        rec = records[idx]
        page_key = (rec["pdf_path"], rec["page"])
        if rec["has_images"] and page_key not in seen_pages and len(seen_pages) < 2:
            seen_pages.add(page_key)
            st.session_state.turn_images.append({
                "caption": f"{rec['filename']} — Page {rec['page']}",
                "pdf_path": rec["pdf_path"],
                "page": rec["page"]
            })

    return "\n---\n".join(records[i]["text"] for i in top_idx)

def render_pdf_page(pdf_path, page_num):
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=150)
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes

system_prompt = """
You are a strict fourth-semester engineering study assistant.
1. ALWAYS call `search_subject_notes` before answering.
2. Answer strictly from the retrieved course notes and cite [PDF Name | Page].
3. Format all mathematical equations cleanly using LaTeX ($...$ for inline, $$...$$ for block formulas).
4. When explaining state machines (TOC), circuits (ADC), trees/graphs (DAA), or pipelines (CA/SPOS), also draw a clean ASCII diagram in a code block alongside your explanation.
5. If the user enters a broad topic name, list all subtopics, formulas, and key points found in the notes.
6. If something is not in the notes, say clearly that it is not covered in the uploaded PDFs.
"""

if selected_subject not in st.session_state.chats:
    st.session_state.chats[selected_subject] = client.chats.create(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[search_subject_notes],
            temperature=0.2,
        )
    )

st.caption(f"Currently in **{selected_subject}** chat ({len(records)} chunks indexed)")

# 4. Render ONLY the active subject's chat history & saved PDF page images
for msg in st.session_state.histories[selected_subject]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for img in msg.get("images", []):
            st.image(img["bytes"], caption=img["caption"], use_container_width=True)

# 5. Chat Input for the active subject
if prompt := st.chat_input(f"Ask anything in {selected_subject}..."):
    st.session_state.histories[selected_subject].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.turn_images = []
    with st.chat_message("assistant"):
        with st.spinner(f"Searching {selected_subject} notes..."):
            response = st.session_state.chats[selected_subject].send_message(prompt)
            st.markdown(response.text)

            rendered_imgs = []
            for img_info in st.session_state.turn_images:
                img_bytes = render_pdf_page(img_info["pdf_path"], img_info["page"])
                st.image(img_bytes, caption=img_info["caption"], use_container_width=True)
                rendered_imgs.append({"bytes": img_bytes, "caption": img_info["caption"]})

    st.session_state.histories[selected_subject].append({
        "role": "assistant",
        "content": response.text,
        "images": rendered_imgs
    })
    
