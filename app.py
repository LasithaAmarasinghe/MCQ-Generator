"""
Flask Web Application for RAG-based MCQ Generation

This web interface allows users to:
1. Upload documents (PDF, DOCX, TXT)
2. Process documents and extract key concepts
3. Generate multiple-choice questions
4. Download results
"""

from flask import Flask, render_template, request, jsonify, send_file, session
from werkzeug.utils import secure_filename
import os
import json
import traceback
from datetime import datetime
import io
import zipfile

# Import RAG components
from rag_pipeline import RAGPipeline
from concept_extractor import extract_key_concepts

# Import document readers
try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

try:
    import docx
except ImportError:
    docx = None

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-in-production'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'

# Create necessary folders
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs('static', exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'txt', 'pdf', 'docx', 'doc'}

# Global pipeline instance (in production, use proper session management)
pipelines = {}


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text_from_pdf(filepath):
    """Extract text from PDF file"""
    if PyPDF2 is None:
        raise ImportError("PyPDF2 not installed. Install with: pip install PyPDF2")
    
    text = ""
    with open(filepath, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
    return text


def extract_text_from_docx(filepath):
    """Extract text from DOCX file"""
    if docx is None:
        raise ImportError("python-docx not installed. Install with: pip install python-docx")
    
    doc = docx.Document(filepath)
    text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
    return text


def extract_text_from_file(filepath):
    """Extract text from various file formats"""
    ext = filepath.rsplit('.', 1)[1].lower()
    
    if ext == 'txt':
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    elif ext == 'pdf':
        return extract_text_from_pdf(filepath)
    elif ext in ['docx', 'doc']:
        return extract_text_from_docx(filepath)
    else:
        raise ValueError(f"Unsupported file format: {ext}")


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload"""
    try:
        # Check if files were uploaded
        if 'files' not in request.files:
            return jsonify({'error': 'No files uploaded'}), 400
        
        files = request.files.getlist('files')
        
        if not files or files[0].filename == '':
            return jsonify({'error': 'No files selected'}), 400
        
        # Generate session ID
        session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        session['session_id'] = session_id
        
        # Process uploaded files
        documents = []
        metadata = []
        
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{session_id}_{filename}")
                file.save(filepath)
                
                # Extract text
                try:
                    text = extract_text_from_file(filepath)
                    documents.append(text)
                    metadata.append({
                        'filename': filename,
                        'upload_time': datetime.now().isoformat()
                    })
                except Exception as e:
                    return jsonify({'error': f'Error processing {filename}: {str(e)}'}), 400
        
        if not documents:
            return jsonify({'error': 'No valid documents to process'}), 400
        
        # Create RAG pipeline
        pipeline = RAGPipeline()
        pipeline.add_documents(documents, chunk_size=400, metadata=metadata)
        
        # Store pipeline in session
        pipelines[session_id] = pipeline
        
        # Get statistics
        stats = pipeline.get_statistics()
        
        return jsonify({
            'success': True,
            'session_id': session_id,
            'num_documents': len(documents),
            'num_chunks': stats['vector_store_stats']['num_documents'],
            'filenames': [m['filename'] for m in metadata]
        })
    
    except Exception as e:
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500


@app.route('/extract_concepts', methods=['POST'])
def extract_concepts():
    """Extract key concepts from uploaded documents"""
    try:
        data = request.json
        session_id = data.get('session_id') or session.get('session_id')
        method = data.get('method', 'combined')
        top_n = data.get('top_n', 10)
        
        if not session_id or session_id not in pipelines:
            return jsonify({'error': 'No documents uploaded'}), 400
        
        pipeline = pipelines[session_id]
        
        # Extract concepts
        concepts = pipeline.extract_concepts_from_documents(method=method, top_n=top_n)
        
        return jsonify({
            'success': True,
            'concepts': [{'text': concept, 'score': float(score)} for concept, score in concepts]
        })
    
    except Exception as e:
        return jsonify({'error': f'Concept extraction failed: {str(e)}'}), 500


@app.route('/generate_mcqs', methods=['POST'])
def generate_mcqs():
    """Generate MCQs from uploaded documents"""
    try:
        data = request.json
        session_id = data.get('session_id') or session.get('session_id')
        num_questions = data.get('num_questions', 5)
        num_options = data.get('num_options', 4)
        query = data.get('query', None)
        question_types = data.get('question_types', None)
        
        if not session_id or session_id not in pipelines:
            return jsonify({'error': 'No documents uploaded'}), 400
        
        pipeline = pipelines[session_id]
        
        # Generate MCQs
        if query:
            mcqs = pipeline.generate_mcqs_from_query(
                query=query,
                num_questions=num_questions,
                num_options=num_options
            )
        else:
            mcqs = pipeline.generate_mcqs_from_documents(
                num_questions=num_questions,
                num_options=num_options,
                question_types=question_types
            )
        
        # Save to file
        output_file = os.path.join(app.config['OUTPUT_FOLDER'], f"{session_id}_mcqs.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(mcqs, f, indent=2, ensure_ascii=False)
        
        return jsonify({
            'success': True,
            'num_questions': len(mcqs),
            'mcqs': mcqs
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'MCQ generation failed: {str(e)}'}), 500


@app.route('/download_mcqs/<format>', methods=['POST'])
def download_mcqs(format):
    """Download generated MCQs in specified format"""
    try:
        data = request.json
        session_id = data.get('session_id') or session.get('session_id')
        mcqs = data.get('mcqs')
        
        if not mcqs:
            return jsonify({'error': 'No MCQs to download'}), 400
        
        if format == 'json':
            # Create JSON file
            output = io.BytesIO()
            output.write(json.dumps(mcqs, indent=2, ensure_ascii=False).encode('utf-8'))
            output.seek(0)
            
            return send_file(
                output,
                mimetype='application/json',
                as_attachment=True,
                download_name=f'mcqs_{session_id}.json'
            )
        
        elif format == 'txt':
            # Create text file
            output = io.StringIO()
            for i, mcq in enumerate(mcqs, 1):
                output.write(f"\n{'='*60}\n")
                output.write(f"Question {i}\n")
                output.write('='*60 + '\n')
                output.write(f"Q: {mcq['question']}\n\n")
                
                for j, option in enumerate(mcq['options']):
                    output.write(f"{chr(65+j)}) {option}\n")
                
                output.write(f"\nCorrect Answer: {chr(65 + mcq['correct_answer'])}\n")
                output.write(f"Type: {mcq.get('type', 'N/A')}\n")
            
            output.seek(0)
            bytes_output = io.BytesIO(output.getvalue().encode('utf-8'))
            
            return send_file(
                bytes_output,
                mimetype='text/plain',
                as_attachment=True,
                download_name=f'mcqs_{session_id}.txt'
            )
        
        elif format == 'html':
            # Create HTML file
            html_content = generate_html_report(mcqs, session_id)
            output = io.BytesIO(html_content.encode('utf-8'))
            
            return send_file(
                output,
                mimetype='text/html',
                as_attachment=True,
                download_name=f'mcqs_{session_id}.html'
            )
        
        else:
            return jsonify({'error': f'Unsupported format: {format}'}), 400
    
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500


def generate_html_report(mcqs, session_id):
    """Generate HTML report for MCQs"""
    html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>MCQ Report - {session_id}</title>
        <style>
            body {{ font-family: Arial, sans-serif; max-width: 800px; margin: 40px auto; padding: 20px; }}
            .question {{ background: #f5f5f5; padding: 20px; margin: 20px 0; border-radius: 8px; }}
            .question h3 {{ color: #333; margin-top: 0; }}
            .options {{ margin: 15px 0; }}
            .option {{ padding: 8px; margin: 5px 0; }}
            .correct {{ background: #d4edda; border-left: 4px solid #28a745; padding-left: 12px; }}
            .meta {{ color: #666; font-size: 0.9em; margin-top: 10px; }}
        </style>
    </head>
    <body>
        <h1>Multiple Choice Questions</h1>
        <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p>Session ID: {session_id}</p>
        <hr>
    """
    
    for i, mcq in enumerate(mcqs, 1):
        html += f"""
        <div class="question">
            <h3>Question {i}</h3>
            <p><strong>{mcq['question']}</strong></p>
            <div class="options">
        """
        
        for j, option in enumerate(mcq['options']):
            css_class = 'option correct' if j == mcq['correct_answer'] else 'option'
            marker = ' ✓ (Correct)' if j == mcq['correct_answer'] else ''
            html += f'<div class="{css_class}">{chr(65+j)}) {option}{marker}</div>\n'
        
        html += f"""
            </div>
            <div class="meta">Type: {mcq.get('type', 'N/A')} | Concept: {mcq.get('concept', 'N/A')}</div>
        </div>
        """
    
    html += """
    </body>
    </html>
    """
    
    return html


@app.route('/clear_session', methods=['POST'])
def clear_session():
    """Clear session data"""
    try:
        session_id = session.get('session_id')
        
        if session_id and session_id in pipelines:
            del pipelines[session_id]
        
        session.clear()
        
        return jsonify({'success': True})
    
    except Exception as e:
        return jsonify({'error': f'Clear session failed: {str(e)}'}), 500


if __name__ == '__main__':
    print("="*70)
    print("RAG MCQ Generation Web Interface")
    print("="*70)
    print("\nStarting Flask server...")
    print("Open your browser and go to: http://127.0.0.1:5000")
    print("\nPress Ctrl+C to stop the server")
    print("="*70)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
