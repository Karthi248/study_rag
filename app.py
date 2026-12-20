import os
import glob
import pickle
import numpy as np
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types

client = genai.Client()  # Reads GEMINI_API_KEY automatically from Render Environment Variables

st.set_page_config(page_title="Sem 4 Study RAG", page_icon="📚", layout="centered")
st.title("📚 Sem 4 Study Assistant")

INDEX_FILE = "sem4_index.pkl"

# Builds the index automatically from the courses/ folder on first run
@st.cache_resource
def get_index():
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "rb") as f:
            return pickle.load(f)

    chunks = []
    for pdf_path in glob.glob("courses/*.pdf"):
        subject = os.path.basename(pdf_path)
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for i in range(0, len(text), 800):
                snippet = text[i:i+800].strip()
                if len(snippet) > 50:
                    chunks.append(f"[{subject} | Page {page_num}]\n{snippet}")

    all_vectors = []
    for i in range(0, len(chunks), 100):
        res = client.models.embed_content(
            model="text-embedding-004",
            contents=chunks[i:i+100]
        )
        all_vectors.extend([e.values for e in res.embeddings])

    data = (chunks, np.array(all_vectors))
    with open(INDEX_FILE, "wb") as f:
        pickle.dump(data, f)
    return data

with st.spinner("Loading your 6 courses (first boot takes ~30 seconds)..."):
    chunks, vectors = get_index()

def search_courses(query: str) -> str:
    """Search across all 6 fourth-semester course PDFs."""
    q_vec = client.models.embed_content(
        model="text-embedding-004",
        contents=query
    ).embeddings[0].values
    scores = np.dot(vectors, q_vec)
    top_idx = np.argsort(scores)[-3:][::-1]
    return "\n---\n".join(chunks[i] for i in top_idx)

system_prompt = """
You are a strict fourth-semester engineering study assistant.
- Always call `search_courses` before answering.
- Answer strictly using the retrieved course material and cite [PDF Name | Page].
- If a topic is missing from the PDFs, state that clearly.
"""

if "chat" not in st.session_state:
    st.session_state.chat = client.chats.create(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[search_courses],
            temperature=0.2,
        )
    )
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask anything from your 6 subjects..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching your notes..."):
            response = st.session_state.chat.send_message(prompt)
            st.markdown(response.text)
    st.session_state.messages.append({"role": "assistant", "content": response.text})
  
