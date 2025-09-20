import os
import re
import sys
import tempfile
from collections import Counter

# PDF Handling
try:
    import pdfplumber
    import fitz
except Exception as e:
    raise SystemExit(
        "Please install pdfplumber and pymupdf (pip install pdfplumber pymupdf)"
    )

# Embeddings & FAISS (preferred)
HAVE_ST = True
try:
    from sentence_transformers import SentenceTransformer
    import faiss
except Exception:
    HAVE_ST = False

# Optional transformer models (for nicer summaries/explanations)
HAVE_TRANSFORMERS = True
try:
    from transformers import pipeline
except Exception:
    HAVE_TRANSFORMERS = False

# UI (Gradio)
try:
    import gradio as gr
except Exception:
    gr = None

# ---------------- Extraction ----------------


def extract_text_and_captions(pdf_path):
    """Return (full_text, captions_list)"""
    text_pages = []
    captions = []

    # First try PyMuPDF for better text extraction
    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            # Extract text with layout preserved
            text = page.get_text("text", flags=fitz.TEXT_PRESERVE_IMAGES)
            text_pages.append(text)

            # Look for captions
            blocks = page.get_text("blocks")
            for b in blocks:
                if len(b) > 4 and b[4]:  # b[4] is the text content
                    txt = b[4].strip()
                    if re.search(
                        r"(^Figure\s*\d+|Figure\s*[\d.]+|Fig\.\s*[\d.]+|Table\s*[\d.]+)",
                        txt,
                        re.I,
                    ):
                        captions.append(txt)

    except Exception as e:
        print(f"PyMuPDF extraction error: {e}")
        # Fallback to pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                try:
                    text = page.extract_text() or ""
                    text_pages.append(text)
                except Exception:
                    text_pages.append("")

    # Clean and join the text
    full_text = "\n".join(t for t in text_pages if t.strip())

    # Basic text cleaning
    full_text = re.sub(r"\s+", " ", full_text)  # Normalize whitespace
    full_text = re.sub(r"-\n", "", full_text)  # Handle hyphenated words

    return full_text, captions


def extract_tables_pdfplumber(pdf_path):
    """Attempt to extract tables with pdfplumber's table extraction.
    Returns list of CSV-like strings.
    """
    tables = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                try:
                    # extract_tables returns list of tables (list of rows)
                    for table in page.extract_tables():
                        rows = [
                            ",".join(
                                [
                                    '"'
                                    + (cell.replace('"', '""') if cell else "")
                                    + '"'
                                    for cell in row
                                ]
                            )
                            for row in table
                        ]
                        tables.append("\n".join(rows))
                except Exception:
                    continue
    except Exception:
        pass
    return tables


# ---------------- Chunking ----------------


def chunk_text(text, chunk_size=400):
    """Split text into chunks, trying to keep sentences together."""
    if not text:
        return []

    # First split into sentences
    sentences = []
    for sent in re.split(r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s", text):
        sent = sent.strip()
        if sent:
            sentences.append(sent)

    # Then group sentences into chunks
    chunks = []
    current_chunk = []
    current_length = 0

    for sent in sentences:
        sent_length = len(sent.split())
        if current_length + sent_length > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sent]
            current_length = sent_length
        else:
            current_chunk.append(sent)
            current_length += sent_length

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ---------------- Embeddings / Retrieval ----------------
EMBEDDER = None
FAISS_INDEX = None


def init_embedder(model_name="all-MiniLM-L6-v2"):
    global EMBEDDER
    if EMBEDDER is None:
        EMBEDDER = SentenceTransformer(model_name)


def build_faiss(chunks):
    global EMBEDDER, FAISS_INDEX
    if not HAVE_ST:
        return None
    init_embedder()
    vectors = EMBEDDER.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
    d = vectors.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(vectors)
    FAISS_INDEX = index
    return index


def retrieve_with_faiss(query, chunks, index, top_k=3):
    init_embedder()
    query_vector = EMBEDDER.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vector, top_k)
    results = []
    for index in indices[0]:
        if 0 <= index < len(chunks):
            results.append(chunks[index])
    return results


# Fallback lightweight keyword retrieval
def retrieve_keyword(query, chunks, top_k=3):
    qset = set(re.findall(r"\w+", query.lower()))
    scores = []
    for chunk in chunks:
        cset = set(re.findall(r"\w+", chunk.lower()))
        scores.append((len(qset & cset), chunk))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [chunk for score, chunk in scores[:top_k] if score > 0]


# ---------------- Summarization & Explanation ----------------
import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize, word_tokenize


def freq_summarizer(text, max_sent=5):
    if not text or not text.strip():
        return ""
    sents = sent_tokenize(text)
    words = [word.lower() for word in word_tokenize(text) if word.isalpha()]
    freq = Counter(words)
    scores = {
        sent: sum(
            freq.get(word.lower(), 0) for word in word_tokenize(sent) if word.isalpha()
        )
        for sent in sents
    }
    top = sorted(scores, key=scores.get, reverse=True)[:max_sent]
    return " ".join(top)


# Optional AI summarizer/explainer
AI_SUMMARIZER = None
AI_EXPLAINER = None
USE_AI = False

if HAVE_TRANSFORMERS:
    try:
        from transformers import pipeline

        AI_SUMMARIZER = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
        AI_EXPLAINER = pipeline("text2text-generation", model="google/flan-t5-small")
        USE_AI = True
    except Exception:
        USE_AI = False


def hybrid_summary(text, max_sent=5):
    if not text or not text.strip():
        return ""

    # First try to clean the text
    text = re.sub(r"\s+", " ", text)  # Normalize whitespace
    text = re.sub(r"\s*-\s*", "-", text)  # Fix broken hyphenated words

    # If the text is very short, just return it
    if len(text.split()) < 20:
        return text

    # Split long text into chunks that fit the model's context window
    def split_into_chunks(t, max_tokens=500):
        sentences = re.split(r"(?<=[.!?])\s+", t)
        chunks = []
        current_chunk = []
        current_length = 0

        for sent in sentences:
            sent_length = len(sent.split())
            if current_length + sent_length > max_tokens and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sent]
                current_length = sent_length
            else:
                current_chunk.append(sent)
                current_length += sent_length

        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return chunks

    # If we have the AI summarizer, use it
    if USE_AI and AI_SUMMARIZER is not None:
        try:
            # Limit input size to avoid token limits
            words = text.split()
            # If text is too long, split and summarize chunks
            if len(words) > 500:
                chunks = split_into_chunks(text)
                chunk_summaries = []

                for chunk in chunks:
                    try:
                        summary = AI_SUMMARIZER(
                            chunk, max_length=500, min_length=30, do_sample=False
                        )
                        if summary and isinstance(summary, list) and len(summary) > 0:
                            chunk_summaries.append(summary[0].get("summary_text", ""))
                    except Exception as e:
                        print(f"Chunk summarization failed: {e}")
                        chunk_summaries.append(freq_summarizer(chunk, 2))

                # Combine chunk summaries
                combined = " ".join(chunk_summaries)
                if len(combined.split()) > 100:  # If still too long, summarize again
                    return hybrid_summary(combined, max_sent)
                return combined
            else:
                # Text is short enough for direct processing
                summary = AI_SUMMARIZER(
                    text, max_length=500, min_length=30, do_sample=False
                )
                if summary and isinstance(summary, list) and len(summary) > 0:
                    return summary[0].get("summary_text", "")
        except Exception as e:
            print(f"AI summarization failed: {e}")
            # Fall through to frequency-based summarizer

    # Fall back to frequency-based summarization
    return freq_summarizer(text, max_sent)


def explain_layman(text):
    if not text:
        return ""
    if USE_AI and AI_EXPLAINER is not None:
        try:
            prompt = f"Explain this in very simple terms for a non-expert:\n{text}"
            return AI_EXPLAINER(prompt, max_new_tokens=150)[0]["generated_text"]
        except Exception:
            pass

    # Fallback to simple rule-based replacements
    repl = {
        "convolutional neural network": "a type of computer program that learns from images",
        "neural network": "a computer program that learns from data",
        "state-of-the-art": "one of the best methods currently",
        "statistically significant": "unlikely to be due to random chance",
        "dataset": "a collection of data",
        "accuracy": "how often the method is correct",
        "baseline": "a simple method used for comparison",
    }
    s = text
    for k, v in repl.items():
        s = re.sub(re.escape(k), v, s, flags=re.I)
    sents = sent_tokenize(s)
    return " ".join(sents[:2]) if sents else s


# ---------------- PaperBot class ----------------
class PaperBot:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        self.text, self.captions = extract_text_and_captions(pdf_path)
        self.tables = extract_tables_pdfplumber(pdf_path)

        # Pre-process text to remove common PDF artifacts
        self.text = self.clean_text(self.text)

        # Only use the main text for chunking, not tables
        self.chunks = chunk_text(self.text)
        self.index = None

        if HAVE_ST and self.chunks:
            try:
                self.index = build_faiss(self.chunks)
            except Exception as e:
                print(f"Warning: Could not build FAISS index: {e}")
                self.index = None

        self.history = []

    @staticmethod
    def clean_text(text):
        """Clean up common PDF text artifacts."""
        if not text:
            return ""

        # Remove common PDF artifacts
        text = re.sub(r"-\n(\w)", r"\1", text)  # Fix hyphenated words
        text = re.sub(r"\s+", " ", text)  # Normalize whitespace
        text = re.sub(r"\s*-\s*", "-", text)  # Fix broken hyphenated words
        text = re.sub(r"\s*\.\s*", ". ", text)  # Fix spacing around periods
        text = re.sub(r"\s+", " ", text)  # One more pass to fix any new double spaces

        return text.strip()

    def ask(self, query):
        q = query.strip().lower()
        if not q:
            return "Please type a question."

        try:
            if q.lower() == "summary":
                summ = hybrid_summary(self.text, max_sent=3)
                lay = explain_layman(summ)
                ans = f"Summary:\n{summ}\n\nLayman's Explanation:\n{lay}"
                self.history.append({"q": query, "a": ans})
                return ans
            if q.lower().startswith("explain table"):
                m = re.search(r"explain table\s*(\d+)", q, re.I)
                if m and self.tables:
                    idx = int(m.group(1)) - 1
                    if 0 <= idx < len(self.tables):
                        t = self.tables[idx]
                        summ = hybrid_summary(t)
                        lay = explain_layman(summ)
                        ans = f"Table {idx + 1} summary:\n{summ}\n\nLayman:\n{lay}"
                        self.history.append({"q": q, "a": ans})
                        return ans
                    return f"Table {idx + 1} not found; document has {len(self.tables)} tables."
                if self.tables:
                    merged = "\n".join(self.tables[:3])
                    summ = hybrid_summary(merged)
                    lay = explain_layman(summ)
                    ans = f"Tables summary:\n{summ}\n\nLayman:\n{lay}"
                    self.history.append({"q": q, "a": ans})
                    return ans
                return "No tables found."
            if q.lower().startswith("explain figure") or q.lower().startswith(
                "what does figure"
            ):
                m = re.search(r"figure\s*(\d+)", q, re.I)
                if m and self.captions:
                    num = int(m.group(1))
                    for c in self.captions:
                        if re.search(r"figure\s*" + str(num), c, re.I) or re.search(
                            r"fig\.\s*" + str(num), c, re.I
                        ):
                            summ = hybrid_summary(c)
                            lay = explain_layman(summ)
                            ans = f"Figure {num} caption summary:\n{summ}\n\nLayman:\n{lay}"
                            self.history.append({"q": q, "a": ans})
                            return ans
                if self.captions:
                    merged = "\n".join(self.captions[:3])
                    summ = hybrid_summary(merged)
                    lay = explain_layman(summ)
                    ans = f"Captions summary:\n{summ}\n\nLayman:\n{lay}"
                    self.history.append({"q": q, "a": ans})
                    return ans
                return "No figure captions found."

            # general retrieval
            retrieved = []
            if self.index is not None and HAVE_ST:
                try:
                    retrieved = retrieve_with_faiss(q, self.chunks, self.index, top_k=3)
                except Exception:
                    retrieved = []
            if not retrieved:
                retrieved = retrieve_keyword(q, self.chunks, top_k=3)
            if not retrieved:
                summ = hybrid_summary(self.text)
                lay = explain_layman(summ)
                ans = f"(no match) Overall summary:\n{summ}\n\nLayman:\n{lay}"
                self.history.append({"q": q, "a": ans})
                return ans
            merged = " ".join(retrieved)
            summ = hybrid_summary(merged)
            lay = explain_layman(summ)
            ans = f"Retrieved summary:\n{summ}\n\nLayman:\n{lay}"
            self.history.append({"q": q, "a": ans})
            return ans
        except Exception as e:
            print(f"Error processing query: {e}")
            return "I encountered an error processing your request. The document might be too large or complex. Please try a more specific question."


# ---------------- Gradio UI ----------------
if gr is not None:
    BOT = {"bot": None}
    CHAT_HISTORY = []

    def add_text(history, text):
        if not text.strip():
            return history, ""
        history = history + [{"role": "user", "content": text}]
        return history, ""

    def bot_response(history, _):
        if not BOT.get("bot"):
            history = history + [
                {"role": "assistant", "content": "Please upload a PDF first."}
            ]
            return history

        query = history[-1]["content"]
        try:
            response = BOT["bot"].ask(query)
            history[-1] = {"role": "user", "content": query}
            history = history + [{"role": "assistant", "content": response}]
            return history
        except Exception as e:
            print(f"Error: {e}")
            history[-1] = {"role": "user", "content": query}
            history = history + [{"role": "assistant", "content": response}]
            return history

    def clear_chat():
        CHAT_HISTORY.clear()
        return []

    def ui_load(file_obj):
        if not file_obj:
            return "Upload a PDF"
        try:
            pdf_path = None

            if isinstance(file_obj, str):
                pdf_path = file_obj
            elif hasattr(file_obj, "name") and isinstance(
                getattr(file_obj, "name"), str
            ):
                pdf_path = getattr(file_obj, "name")
            elif (
                isinstance(file_obj, dict)
                and "name" in file_obj
                and isinstance(file_obj["name"], str)
            ):
                pdf_path = file_obj["name"]
            else:
                # Fallback: try to read bytes and write to a temp file
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                if hasattr(file_obj, "read"):
                    data = file_obj.read()
                else:
                    # Last resort: try to coerce to bytes (may fail for unsupported types)
                    data = bytes(file_obj)
                tmp.write(data)
                tmp.close()
                pdf_path = tmp.name

            BOT["bot"] = PaperBot(pdf_path)
            return "Loaded PDF. Use Generate Report or ask queries."
        except Exception as e:
            return f"Failed to load PDF: {e}"

    def ui_report(history):
        bot = BOT.get("bot")
        if not bot:
            history = history + [{"role": "assistant", "content": "Please upload a PDF first."}]
            return history
        try:
            summary = hybrid_summary(bot.text + "\n" + "\n".join(bot.captions + bot.tables))
            lay = explain_layman(summary)
            caps = "\n\n".join(bot.captions[:10]) if bot.captions else "None"
            tbs = "\n\n".join(bot.tables[:5]) if bot.tables else "None"
            out = f"Summary:\n{summary}\n\nLayman:\n{lay}\n\nCaptions (sample):\n{caps}\n\nTables (sample):\n{tbs}"
            history = history + [{"role": "assistant", "content": out}]
            return history
        except Exception as e:
            history = history + [{"role": "assistant", "content": f"Failed to generate report: {e}"}]
            return history

    def ui_ask(q):
        bot = BOT.get("bot")
        if not bot:
            return "No PDF loaded."
        return bot.ask(q)

    with gr.Blocks(theme=gr.themes.Soft()) as app:
        gr.Markdown("# PDF Analyzer Chatbot")
        with gr.Row():
            with gr.Column(scale=1):
                pdf = gr.File(label="Upload PDF (.pdf)", file_types=[".pdf"])
                load = gr.Button("Load PDF", variant="primary")
                status = gr.Textbox(label="Status")
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    value=[],
                    elem_id="chatbot",
                    height=500,
                    show_label=False,
                    type="messages",
                )
                with gr.Row():
                    msg = gr.Textbox(
                        label="Type your question",
                        placeholder="Ask me anything about the PDF...",
                        show_label=False,
                        container=False,
                        scale=7,
                    )
                    submit_btn = gr.Button("Send", variant="primary", scale=1)
                    report_btn = gr.Button("Generate Report", variant="secondary", scale=1)
                clear_btn = gr.Button("Clear Chat", variant="secondary")

        load.click(ui_load, inputs=[pdf], outputs=[status], api_name="load_pdf")

        msg.submit(add_text, [chatbot, msg], [chatbot, msg]).then(
            bot_response, [chatbot], [chatbot]
        )
        submit_btn.click(add_text, [chatbot, msg], [chatbot, msg]).then(
            bot_response, [chatbot], [chatbot]
        )

        report_request = gr.Text(visible=False, value="Generate a comprehensive report for this document.")
        report_btn.click(add_text, [chatbot, report_request], [chatbot, msg]).then(
            ui_report, [chatbot], [chatbot]
        )

        clear_btn.click(clear_chat, None, [chatbot], queue=False)

    if __name__ == "__main__":
        app.launch(share=False)
else:
    print("Gradio not installed. Use PaperBot programmatically.")
