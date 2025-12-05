"""
Document Processing Module

Handles text preprocessing, chunking, and preparation for concept extraction and MCQ generation.
"""

from typing import List, Dict, Optional
import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
import spacy

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class DocumentProcessor:
    """
    Processes documents for concept extraction and MCQ generation.
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        """
        Initialize the document processor.
        
        Args:
            spacy_model: Name of the spaCy model to use
        """
        self.nlp = None
        self.spacy_model_name = spacy_model
        self.stop_words = set(stopwords.words('english'))
    
    def _load_spacy(self):
        """Lazy load spaCy model"""
        if self.nlp is None:
            try:
                self.nlp = spacy.load(self.spacy_model_name)
            except OSError:
                print(f"SpaCy model '{self.spacy_model_name}' not found.")
                return None
        return self.nlp
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep sentence structure
        text = re.sub(r'[^\w\s.,!?;:\-\(\)]', '', text)
        
        # Fix spacing around punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        text = re.sub(r'([.,!?;:])\s*', r'\1 ', text)
        
        return text.strip()
    
    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Text to split
            
        Returns:
            List of sentences
        """
        sentences = sent_tokenize(text)
        return [s.strip() for s in sentences if s.strip()]
    
    def chunk_text(
        self,
        text: str,
        chunk_size: int = 500,
        overlap: int = 50,
        split_by: str = 'sentences'
    ) -> List[Dict[str, any]]:
        """
        Split text into chunks for processing.
        
        Args:
            text: Text to chunk
            chunk_size: Target size of each chunk (in characters or sentences)
            overlap: Number of characters/sentences to overlap between chunks
            split_by: 'sentences' or 'characters'
            
        Returns:
            List of dictionaries containing chunk information
        """
        if split_by == 'sentences':
            return self._chunk_by_sentences(text, chunk_size, overlap)
        else:
            return self._chunk_by_characters(text, chunk_size, overlap)
    
    def _chunk_by_sentences(
        self,
        text: str,
        num_sentences: int = 5,
        overlap_sentences: int = 1
    ) -> List[Dict[str, any]]:
        """
        Chunk text by sentences with overlap.
        
        Args:
            text: Text to chunk
            num_sentences: Number of sentences per chunk
            overlap_sentences: Number of sentences to overlap
            
        Returns:
            List of chunk dictionaries
        """
        sentences = self.split_into_sentences(text)
        chunks = []
        
        for i in range(0, len(sentences), num_sentences - overlap_sentences):
            chunk_sentences = sentences[i:i + num_sentences]
            chunk_text = ' '.join(chunk_sentences)
            
            chunks.append({
                'text': chunk_text,
                'start_sentence': i,
                'end_sentence': min(i + num_sentences, len(sentences)),
                'num_sentences': len(chunk_sentences)
            })
            
            if i + num_sentences >= len(sentences):
                break
        
        return chunks
    
    def _chunk_by_characters(
        self,
        text: str,
        chunk_size: int = 500,
        overlap: int = 50
    ) -> List[Dict[str, any]]:
        """
        Chunk text by character count with overlap.
        
        Args:
            text: Text to chunk
            chunk_size: Number of characters per chunk
            overlap: Number of characters to overlap
            
        Returns:
            List of chunk dictionaries
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence ending punctuation
                chunk_text = text[start:end]
                last_period = max(
                    chunk_text.rfind('.'),
                    chunk_text.rfind('!'),
                    chunk_text.rfind('?')
                )
                
                if last_period > chunk_size * 0.5:  # Only break if we're past halfway
                    end = start + last_period + 1
            
            chunks.append({
                'text': text[start:end].strip(),
                'start_char': start,
                'end_char': end,
                'length': end - start
            })
            
            start = end - overlap
        
        return chunks
    
    def extract_sentences_with_keywords(
        self,
        text: str,
        keywords: List[str],
        context_sentences: int = 1
    ) -> List[Dict[str, any]]:
        """
        Extract sentences containing specific keywords with context.
        
        Args:
            text: Source text
            keywords: List of keywords to search for
            context_sentences: Number of surrounding sentences to include
            
        Returns:
            List of dictionaries with matching sentences and context
        """
        sentences = self.split_into_sentences(text)
        results = []
        
        for i, sentence in enumerate(sentences):
            # Check if any keyword appears in the sentence
            sentence_lower = sentence.lower()
            matching_keywords = [kw for kw in keywords if kw.lower() in sentence_lower]
            
            if matching_keywords:
                # Get context
                start_idx = max(0, i - context_sentences)
                end_idx = min(len(sentences), i + context_sentences + 1)
                context = ' '.join(sentences[start_idx:end_idx])
                
                results.append({
                    'sentence': sentence,
                    'context': context,
                    'keywords': matching_keywords,
                    'sentence_index': i
                })
        
        return results
    
    def get_important_sentences(
        self,
        text: str,
        num_sentences: int = 5,
        method: str = 'position'
    ) -> List[str]:
        """
        Extract the most important sentences from text.
        
        Args:
            text: Source text
            num_sentences: Number of sentences to extract
            method: 'position' (first/last), 'length' (longest), or 'keywords'
            
        Returns:
            List of important sentences
        """
        sentences = self.split_into_sentences(text)
        
        if len(sentences) <= num_sentences:
            return sentences
        
        if method == 'position':
            # Take first and last sentences (usually contain key info)
            n = num_sentences // 2
            return sentences[:n] + sentences[-n:]
        
        elif method == 'length':
            # Assume longer sentences contain more information
            sorted_sentences = sorted(sentences, key=len, reverse=True)
            return sorted_sentences[:num_sentences]
        
        elif method == 'keywords':
            # Score sentences by keyword density
            nlp = self._load_spacy()
            if nlp is None:
                return sentences[:num_sentences]
            
            scores = []
            for sentence in sentences:
                doc = nlp(sentence)
                # Count important POS tags (nouns, verbs, adjectives)
                important_words = sum(1 for token in doc 
                                     if token.pos_ in ['NOUN', 'VERB', 'ADJ', 'PROPN'])
                scores.append(important_words / len(doc) if len(doc) > 0 else 0)
            
            # Get indices of top sentences
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:num_sentences]
            return [sentences[i] for i in sorted(top_indices)]
        
        return sentences[:num_sentences]
    
    def remove_stopwords(self, text: str) -> str:
        """
        Remove stopwords from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with stopwords removed
        """
        words = word_tokenize(text)
        filtered_words = [w for w in words if w.lower() not in self.stop_words]
        return ' '.join(filtered_words)
    
    def extract_definitions(self, text: str) -> List[Dict[str, str]]:
        """
        Extract term definitions from text (sentences with "is", "means", "refers to", etc.).
        
        Args:
            text: Source text
            
        Returns:
            List of dictionaries with term and definition
        """
        sentences = self.split_into_sentences(text)
        definitions = []
        
        # Patterns that indicate definitions
        patterns = [
            r'(.+?)\s+is\s+(.+)',
            r'(.+?)\s+means\s+(.+)',
            r'(.+?)\s+refers to\s+(.+)',
            r'(.+?)\s+can be defined as\s+(.+)',
            r'(.+?):\s+(.+)',
        ]
        
        for sentence in sentences:
            for pattern in patterns:
                match = re.match(pattern, sentence, re.IGNORECASE)
                if match:
                    term = match.group(1).strip()
                    definition = match.group(2).strip()
                    
                    # Basic validation
                    if len(term.split()) <= 5 and len(definition.split()) >= 3:
                        definitions.append({
                            'term': term,
                            'definition': definition,
                            'full_sentence': sentence
                        })
                    break
        
        return definitions


def preprocess_document(
    text: str,
    clean: bool = True,
    chunk: bool = False,
    chunk_size: int = 500,
    extract_definitions: bool = False
) -> Dict[str, any]:
    """
    Main function to preprocess a document.
    
    Args:
        text: Raw document text
        clean: Whether to clean the text
        chunk: Whether to chunk the text
        chunk_size: Size of chunks if chunking
        extract_definitions: Whether to extract definitions
        
    Returns:
        Dictionary with processed document information
    """
    processor = DocumentProcessor()
    
    result = {
        'original_text': text,
        'cleaned_text': None,
        'sentences': None,
        'chunks': None,
        'definitions': None
    }
    
    if clean:
        result['cleaned_text'] = processor.clean_text(text)
        working_text = result['cleaned_text']
    else:
        working_text = text
    
    result['sentences'] = processor.split_into_sentences(working_text)
    
    if chunk:
        result['chunks'] = processor.chunk_text(working_text, chunk_size=chunk_size)
    
    if extract_definitions:
        result['definitions'] = processor.extract_definitions(working_text)
    
    return result


if __name__ == "__main__":
    # Example usage
    sample_text = """
    Machine learning is a subset of artificial intelligence. It focuses on the development 
    of algorithms and statistical models. Deep learning uses neural networks with multiple 
    layers to progressively extract higher-level features. Supervised learning involves 
    training a model on labeled data, where the correct output is known. Unsupervised learning 
    deals with unlabeled data and aims to find hidden patterns or structures.
    """
    
    processor = DocumentProcessor()
    
    print("=== Cleaned Text ===")
    cleaned = processor.clean_text(sample_text)
    print(cleaned)
    
    print("\n=== Sentences ===")
    sentences = processor.split_into_sentences(cleaned)
    for i, sent in enumerate(sentences, 1):
        print(f"{i}. {sent}")
    
    print("\n=== Chunks ===")
    chunks = processor.chunk_text(cleaned, chunk_size=100, split_by='characters')
    for i, chunk in enumerate(chunks, 1):
        print(f"Chunk {i}: {chunk['text'][:50]}...")
    
    print("\n=== Definitions ===")
    definitions = processor.extract_definitions(cleaned)
    for defn in definitions:
        print(f"Term: {defn['term']}")
        print(f"Definition: {defn['definition']}\n")
