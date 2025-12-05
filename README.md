# RAG-Based MCQ Generation System

A Retrieval-Augmented Generation (RAG) system that extracts key concepts from educational materials and automatically generates multiple-choice questions (MCQs).

## Features

- **Key Concept Extraction**: Uses BERT, KeyBERT, TF-IDF, and YAKE to extract important concepts from text
- **Document Processing**: Handles various text formats and educational materials
- **MCQ Generation**: Automatically creates multiple-choice questions with distractors
- **RAG Integration**: Uses vector database for efficient retrieval and context-aware generation

## Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Usage

```python
from concept_extractor import extract_key_concepts
from mcq_generator import generate_mcqs

# Extract key concepts from text
text = "Your educational content here..."
concepts = extract_key_concepts(text, method='keybert', top_n=10)

# Generate MCQs
mcqs = generate_mcqs(text, num_questions=5)
```

## Project Structure

- `concept_extractor.py`: Key concept extraction using multiple methods
- `document_processor.py`: Text preprocessing and chunking
- `mcq_generator.py`: MCQ generation logic
- `rag_pipeline.py`: Complete RAG system integration
- `vector_store.py`: Vector database management
- `examples/`: Example usage scripts

## Methods

### Concept Extraction
- **KeyBERT**: BERT-based keyword extraction
- **TF-IDF**: Statistical term importance
- **YAKE**: Keyword extraction algorithm
- **NER**: Named Entity Recognition for important entities

### MCQ Generation
- Uses extracted concepts as question topics
- Generates plausible distractors
- Supports various question types
