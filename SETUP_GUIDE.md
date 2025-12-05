# RAG-Based MCQ Generation System - Setup Guide

## Quick Setup

### 1. Install Dependencies

```cmd
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Run Quick Start Example

```cmd
python examples\quick_start.py
```

## Complete Installation Guide

### Step 1: Create Virtual Environment (Recommended)

```cmd
python -m venv venv
venv\Scripts\activate
```

### Step 2: Install Required Packages

```cmd
pip install -r requirements.txt
```

This will install:
- transformers (BERT models)
- sentence-transformers (embeddings)
- keybert (keyword extraction)
- yake (keyword extraction)
- scikit-learn (TF-IDF)
- spacy (NLP)
- nltk (text processing)
- torch (deep learning)

### Step 3: Download NLP Models

```cmd
python -m spacy download en_core_web_sm
```

Run Python and download NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

## Usage Examples

### Basic Usage - Single Document

```python
from rag_pipeline import RAGPipeline

# Your notes
text = "Your educational content here..."

# Create pipeline and generate MCQs
pipeline = RAGPipeline()
pipeline.add_documents([text])
mcqs = pipeline.generate_mcqs_from_documents(num_questions=5)

# Display
for i, mcq in enumerate(mcqs, 1):
    print(f"Q{i}: {mcq['question']}")
    for j, opt in enumerate(mcq['options']):
        print(f"  {chr(65+j)}) {opt}")
```

### Advanced - Multiple Documents with Queries

```python
from rag_pipeline import RAGPipeline

# Multiple chapters/documents
docs = [chapter1, chapter2, chapter3]

pipeline = RAGPipeline()
pipeline.add_documents(docs)

# Generate MCQs for specific topic
mcqs = pipeline.generate_mcqs_from_query(
    query="machine learning",
    num_questions=5
)
```

### Concept Extraction Only

```python
from concept_extractor import extract_key_concepts

text = "Your text here..."

# Extract using different methods
concepts = extract_key_concepts(text, method='keybert', top_n=10)
# or method='tfidf', 'yake', 'combined'

for concept, score in concepts:
    print(f"{concept}: {score:.4f}")
```

## Module Overview

### 1. `concept_extractor.py`
Extracts key concepts using:
- **KeyBERT**: BERT-based keyword extraction
- **TF-IDF**: Statistical term importance
- **YAKE**: Keyword extraction algorithm
- **NER**: Named entity recognition
- **Combined**: Uses multiple methods

```python
from concept_extractor import extract_key_concepts

concepts = extract_key_concepts(text, method='combined', top_n=10)
```

### 2. `document_processor.py`
Handles text preprocessing:
- Clean and normalize text
- Split into sentences/chunks
- Extract definitions
- Find important sentences

```python
from document_processor import preprocess_document

result = preprocess_document(
    text, 
    clean=True, 
    chunk=True, 
    extract_definitions=True
)
```

### 3. `mcq_generator.py`
Generates multiple-choice questions:
- Definition questions
- Fill-in-the-blank
- Concept-based questions
- Automatic distractor generation

```python
from mcq_generator import generate_mcqs

mcqs = generate_mcqs(text, num_questions=5, num_options=4)
```

### 4. `vector_store.py`
Manages embeddings for semantic search:
- Create document embeddings
- Similarity search
- Save/load vector stores

```python
from vector_store import VectorStore

store = VectorStore()
store.add_documents(texts)
results = store.search("query", top_k=5)
```

### 5. `rag_pipeline.py`
Complete RAG system:
- Combines all modules
- Document chunking and indexing
- Query-based MCQ generation
- Export results

```python
from rag_pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.add_documents(documents)
mcqs = pipeline.generate_mcqs_from_query("topic", num_questions=5)
pipeline.save_mcqs_to_file(mcqs, "output.json")
```

## Features

### Key Concept Extraction Methods

1. **KeyBERT** - Best for semantic relevance
   - Uses BERT embeddings
   - Finds contextually important phrases
   - Good for technical content

2. **TF-IDF** - Fast and reliable
   - Statistical approach
   - Good for general text
   - No model loading required

3. **YAKE** - Language-independent
   - Works without training
   - Good for multilingual content
   - Fast processing

4. **Combined** - Best overall results
   - Merges multiple methods
   - More robust
   - Recommended for production

### MCQ Question Types

1. **Definition Questions**
   - "What is X?"
   - Extracts term definitions
   - Uses surrounding context as distractors

2. **Fill-in-the-Blank**
   - Removes key concept from sentence
   - Tests recall
   - Uses similar words as distractors

3. **Concept Questions**
   - "Which best describes X?"
   - Tests understanding
   - Uses related content as distractors

## Configuration

### Adjust Chunk Size
```python
pipeline.add_documents(texts, chunk_size=500, chunk_overlap=50)
```

### Change Embedding Model
```python
pipeline = RAGPipeline(embedding_model="all-mpnet-base-v2")
```

### Control MCQ Generation
```python
mcqs = pipeline.generate_mcqs_from_documents(
    num_questions=10,
    num_options=4,
    question_types=['definition', 'fill_blank', 'concept']
)
```

## Troubleshooting

### Issue: "SpaCy model not found"
**Solution:**
```cmd
python -m spacy download en_core_web_sm
```

### Issue: "NLTK data not found"
**Solution:**
```python
import nltk
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('stopwords')
```

### Issue: "Out of memory"
**Solution:**
- Reduce chunk_size
- Process fewer documents at once
- Use a smaller embedding model

### Issue: "Poor quality MCQs"
**Solution:**
- Use 'combined' method for concept extraction
- Increase chunk_size for better context
- Provide more comprehensive source material
- Use query-based generation for specific topics

## Performance Tips

1. **Use concept extraction** before MCQ generation for better focus
2. **Chunk documents** appropriately (300-500 words per chunk)
3. **Query-based generation** produces more relevant questions
4. **Combined method** for concept extraction gives best results
5. **Cache vector stores** for repeated use on same documents

## Examples in the Project

- `examples/quick_start.py` - Simplest usage
- `examples/advanced_usage.py` - Full features demo
- `example_usage.py` - Comprehensive examples

Run any example:
```cmd
python examples\quick_start.py
python examples\advanced_usage.py
python example_usage.py
```

## Next Steps

1. Try the quick start example
2. Experiment with your own educational content
3. Adjust parameters for your use case
4. Integrate into your workflow

## Support

For issues or questions:
- Check the example scripts
- Review module docstrings
- Adjust parameters for your specific content type
