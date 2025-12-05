# RAG MCQ Generator - Web Interface

## Quick Start

1. Install dependencies:
```cmd
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

2. Run the web application:
```cmd
python app.py
```

3. Open your browser and go to: **http://127.0.0.1:5000**

## Features

### ✨ Web Interface Features

- **📤 Upload Multiple Documents**: Drag & drop or browse to upload PDF, DOCX, or TXT files
- **🔍 Concept Extraction**: Automatically extract key concepts using multiple methods (KeyBERT, TF-IDF, YAKE, Combined)
- **❓ MCQ Generation**: Generate high-quality multiple-choice questions with customizable options
- **🎯 Query-Based Generation**: Focus questions on specific topics or concepts
- **💾 Multiple Export Formats**: Download as JSON, TXT, or HTML
- **📊 Real-time Statistics**: See document processing stats and progress
- **🎨 Beautiful UI**: Modern, responsive interface with gradient design

### 📋 Supported File Formats

- **PDF** (.pdf) - Extracts text from PDF documents
- **Word** (.docx, .doc) - Processes Word documents
- **Text** (.txt) - Plain text files

### 🛠️ Configuration Options

#### Concept Extraction
- Method: Combined (best), KeyBERT, TF-IDF, or YAKE
- Number of concepts: 5-20

#### MCQ Generation
- Number of questions: 1-20
- Options per question: 2-6
- Optional topic/query filter
- Question types: Definition, Fill-in-the-blank, Concept-based

## Usage Guide

### Step 1: Upload Documents
- Click the upload area or drag & drop files
- Multiple files can be uploaded at once
- Max file size: 16MB per file

### Step 2: View Statistics
- See number of documents processed
- Check how many chunks were created
- Review uploaded file names

### Step 3: Extract Concepts (Optional)
- Choose extraction method
- Select number of concepts
- Click "Extract Concepts"
- View key concepts with scores

### Step 4: Generate MCQs
- Set number of questions
- Choose options per question
- Optionally specify a topic/query
- Click "Generate MCQs"

### Step 5: View and Download
- Review generated questions
- Toggle answer visibility
- Download in preferred format (JSON/TXT/HTML)
- Start over to process new documents

## API Endpoints

### POST /upload
Upload and process documents
```json
Request: FormData with 'files'
Response: {
  "success": true,
  "session_id": "20251205_143022",
  "num_documents": 3,
  "num_chunks": 15,
  "filenames": ["doc1.pdf", "doc2.txt"]
}
```

### POST /extract_concepts
Extract key concepts
```json
Request: {
  "session_id": "20251205_143022",
  "method": "combined",
  "top_n": 10
}
Response: {
  "success": true,
  "concepts": [
    {"text": "machine learning", "score": 0.85},
    {"text": "neural networks", "score": 0.78}
  ]
}
```

### POST /generate_mcqs
Generate MCQs
```json
Request: {
  "session_id": "20251205_143022",
  "num_questions": 5,
  "num_options": 4,
  "query": "machine learning"  // optional
}
Response: {
  "success": true,
  "num_questions": 5,
  "mcqs": [...]
}
```

### POST /download_mcqs/<format>
Download MCQs in specified format (json, txt, html)

### POST /clear_session
Clear current session data

## Project Structure

```
RAG/
├── app.py                    # Flask web application
├── templates/
│   └── index.html           # Main web interface
├── uploads/                 # Uploaded files (auto-created)
├── outputs/                 # Generated MCQ files (auto-created)
├── static/                  # Static assets (auto-created)
├── concept_extractor.py     # Concept extraction logic
├── document_processor.py    # Document processing
├── mcq_generator.py         # MCQ generation
├── vector_store.py          # Vector embeddings
├── rag_pipeline.py          # RAG pipeline
└── requirements.txt         # Dependencies
```

## Production Deployment

### Security Considerations

1. **Change Secret Key**:
```python
app.secret_key = 'your-secure-random-key-here'
```

2. **Use Production Server**:
```cmd
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

3. **Add File Validation**:
- Virus scanning
- File type verification
- Content validation

4. **Enable HTTPS**:
- Use SSL certificates
- Configure reverse proxy (nginx/apache)

5. **Session Management**:
- Use Redis for session storage
- Implement cleanup for old sessions
- Add user authentication

### Environment Variables

Create `.env` file:
```
SECRET_KEY=your-secret-key
MAX_FILE_SIZE=16777216
UPLOAD_FOLDER=uploads
OUTPUT_FOLDER=outputs
DEBUG=False
```

### Performance Optimization

1. **Caching**: Implement Redis caching for pipelines
2. **Async Processing**: Use Celery for background tasks
3. **Load Balancing**: Deploy multiple instances
4. **Database**: Store MCQs in PostgreSQL/MongoDB

## Troubleshooting

### Issue: "PyPDF2 not found"
```cmd
pip install PyPDF2
```

### Issue: "python-docx not found"
```cmd
pip install python-docx
```

### Issue: "Port 5000 already in use"
Change port in app.py:
```python
app.run(debug=True, port=8000)
```

### Issue: "File too large"
Increase limit in app.py:
```python
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB
```

## Tips for Best Results

1. **Document Quality**: Use clear, well-formatted documents
2. **Length**: Optimal document length: 500-5000 words per document
3. **Query-Based**: Use queries for focused questions on specific topics
4. **Combined Method**: Use "Combined" extraction method for best concept quality
5. **Chunk Size**: Default 400 works well; adjust for very long/short documents

## Browser Compatibility

- ✅ Chrome 90+
- ✅ Firefox 88+
- ✅ Safari 14+
- ✅ Edge 90+

## License

This project is for educational purposes.
