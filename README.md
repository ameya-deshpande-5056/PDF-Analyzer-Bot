# PDF Analyzer Chatbot

A powerful Python-based tool for analyzing and interacting with PDF documents through a conversational interface. The chatbot can extract text, tables, and captions from PDFs, and allows users to ask questions about the document's content.

## Features

- **PDF Text Extraction**: Extracts clean text from PDFs while preserving layout
- **Table Extraction**: Automatically identifies and extracts tables from PDFs
- **Semantic Search**: Uses FAISS and sentence transformers for efficient document retrieval
- **Interactive Chat Interface**: Built with Gradio for an easy-to-use web interface
- **AI-Powered Summarization**: Generates concise summaries of document sections
- **Layman's Explanations**: Provides simplified explanations of technical content
- **Multi-document Support**: Work with multiple PDFs in a single session

## Installation

### Prerequisites

- Python 3.7 or higher
- pip (Python package manager)

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/ameya-deshpande-5056/PDF-Analyzer-Bot.git
   cd PDF-Analyzer-Bot
   ```

2. Install the required packages:
   ```bash
   pip install transformers pdfplumber pymupdf sentence-transformers faiss-cpu gradio nltk
   ```

   For GPU support with FAISS (recommended for better performance):
   ```bash
   pip install faiss-gpu
   ```

## Usage

### Running the Application

1. Start the application:
   ```bash
   python pdf_analyze_bot.py
   ```

2. The application will start a local web server. Open your web browser and navigate to the URL shown in the terminal (typically `http://localhost:7860`).

### How to Use

1. **Upload a PDF**: Click the "Upload PDF" button to select a PDF file from your computer.
2. **Ask Questions**: Type your questions about the document in the chat interface.
3. **Get Summaries**: Ask for summaries of specific sections or the entire document.
4. **View Tables**: The bot will automatically extract and display tables from the PDF.
5. **Clear Chat**: Start a new conversation using the "Clear Chat" button.

## Examples

Here are some example queries you can try:

- "What is this document about?"
- "Summarize the key points"
- "What are the main findings?"
- "Explain the methodology in simple terms"
- "Show me the tables in this document"
- "What does Figure 1 show?"

## Technical Details

### Architecture

The application uses the following components:

- **PDF Processing**: `pdfplumber` and `PyMuPDF` for text and table extraction
- **Embeddings**: `sentence-transformers` for generating document embeddings
- **Vector Search**: `FAISS` for efficient similarity search
- **NLP**: `NLTK` for text processing
- **UI**: `Gradio` for the web interface

### Models

By default, the application uses the `all-MiniLM-L6-v2` model from Sentence Transformers for generating embeddings. For summarization and explanation, it falls back to frequency-based methods if transformer models are not available.

## Customization

### Environment Variables

You can customize the application behavior using the following environment variables:

- `MODEL_NAME`: Change the default sentence transformer model
- `CHUNK_SIZE`: Adjust the size of text chunks (default: 400 words)
- `TOP_K_RESULTS`: Number of results to return for each query (default: 3)

### Advanced Usage

You can also use the `PaperBot` class directly in your Python code:

```python
from pdf_analyze_bot import PaperBot

# Initialize with a PDF file
bot = PaperBot("path/to/your/document.pdf")

# Ask questions about the document
response = bot.ask("What is the main topic of this document?")
print(response)
```

## Troubleshooting

### Common Issues

1. **Missing Dependencies**: Ensure all required packages are installed.
2. **PDF Extraction Errors**: Some PDFs with complex layouts or scanned pages may not extract perfectly.
3. **Memory Issues**: Large PDFs may require significant memory. Consider increasing your system's memory or processing smaller chunks.

### Getting Help

If you encounter any issues, please open an issue on the GitHub repository with:
- A description of the problem
- Steps to reproduce
- Any error messages
- The PDF file (if applicable)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- The developers of `pdfplumber`, `PyMuPDF`, `sentence-transformers`, and `FAISS`
- The Gradio team for the excellent UI framework
- All contributors to the open-source projects used in this tool
