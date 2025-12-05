"""
Key Concept Extraction Module

This module provides multiple methods for extracting key concepts from educational text:
- KeyBERT: Uses BERT embeddings to find keywords/keyphrases
- TF-IDF: Statistical approach for term importance
- YAKE: Yet Another Keyword Extractor
- NER: Named Entity Recognition using spaCy
"""

from typing import List, Tuple, Dict, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from keybert import KeyBERT
import yake
import spacy
import nltk
from nltk.tokenize import sent_tokenize
from collections import Counter
import re

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class ConceptExtractor:
    """
    A comprehensive class for extracting key concepts from text using multiple methods.
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        """
        Initialize the concept extractor with necessary models.
        
        Args:
            spacy_model: Name of the spaCy model to use for NER
        """
        self.keybert_model = None
        self.nlp = None
        self.spacy_model_name = spacy_model
        
    def _load_keybert(self):
        """Lazy load KeyBERT model"""
        if self.keybert_model is None:
            self.keybert_model = KeyBERT()
        return self.keybert_model
    
    def _load_spacy(self):
        """Lazy load spaCy model"""
        if self.nlp is None:
            try:
                self.nlp = spacy.load(self.spacy_model_name)
            except OSError:
                print(f"SpaCy model '{self.spacy_model_name}' not found. Run: python -m spacy download {self.spacy_model_name}")
                raise
        return self.nlp
    
    def extract_with_keybert(
        self, 
        text: str, 
        top_n: int = 10,
        keyphrase_ngram_range: Tuple[int, int] = (1, 2),
        stop_words: str = 'english',
        use_mmr: bool = True,
        diversity: float = 0.7
    ) -> List[Tuple[str, float]]:
        """
        Extract key concepts using KeyBERT (BERT-based keyword extraction).
        
        Args:
            text: Input text to extract concepts from
            top_n: Number of top concepts to extract
            keyphrase_ngram_range: Range of n-grams to consider
            stop_words: Stop words to filter out
            use_mmr: Use Maximal Marginal Relevance for diversity
            diversity: Diversity parameter for MMR (0-1)
            
        Returns:
            List of tuples (concept, relevance_score)
        """
        model = self._load_keybert()
        
        keywords = model.extract_keywords(
            text,
            keyphrase_ngram_range=keyphrase_ngram_range,
            stop_words=stop_words,
            top_n=top_n,
            use_mmr=use_mmr,
            diversity=diversity
        )
        
        return keywords
    
    def extract_with_tfidf(
        self,
        text: str,
        top_n: int = 10,
        ngram_range: Tuple[int, int] = (1, 2),
        max_features: int = 100
    ) -> List[Tuple[str, float]]:
        """
        Extract key concepts using TF-IDF scoring.
        
        Args:
            text: Input text to extract concepts from
            top_n: Number of top concepts to extract
            ngram_range: Range of n-grams to consider
            max_features: Maximum number of features for TF-IDF
            
        Returns:
            List of tuples (concept, tfidf_score)
        """
        # Split text into sentences for document-level TF-IDF
        sentences = sent_tokenize(text)
        
        if len(sentences) < 2:
            # If only one sentence, treat it as multiple documents by splitting on punctuation
            sentences = [s.strip() for s in re.split(r'[.!?;]', text) if s.strip()]
        
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            stop_words='english'
        )
        
        try:
            tfidf_matrix = vectorizer.fit_transform(sentences)
            feature_names = vectorizer.get_feature_names_out()
            
            # Get average TF-IDF scores across all sentences
            avg_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
            
            # Sort by score and get top_n
            top_indices = avg_scores.argsort()[-top_n:][::-1]
            
            concepts = [(feature_names[i], avg_scores[i]) for i in top_indices]
            return concepts
        except ValueError as e:
            print(f"TF-IDF extraction failed: {e}")
            return []
    
    def extract_with_yake(
        self,
        text: str,
        top_n: int = 10,
        ngram_size: int = 2,
        deduplication_threshold: float = 0.9
    ) -> List[Tuple[str, float]]:
        """
        Extract key concepts using YAKE (Yet Another Keyword Extractor).
        
        Args:
            text: Input text to extract concepts from
            top_n: Number of top concepts to extract
            ngram_size: Maximum size of n-grams
            deduplication_threshold: Threshold for removing duplicate concepts
            
        Returns:
            List of tuples (concept, yake_score) - lower scores indicate more important keywords
        """
        kw_extractor = yake.KeywordExtractor(
            lan="en",
            n=ngram_size,
            dedupLim=deduplication_threshold,
            top=top_n,
            features=None
        )
        
        keywords = kw_extractor.extract_keywords(text)
        return keywords
    
    def extract_with_ner(
        self,
        text: str,
        entity_types: Optional[List[str]] = None
    ) -> List[Tuple[str, str, int]]:
        """
        Extract named entities using spaCy NER.
        
        Args:
            text: Input text to extract entities from
            entity_types: List of entity types to extract (e.g., ['PERSON', 'ORG', 'GPE'])
                         If None, extracts all types
            
        Returns:
            List of tuples (entity_text, entity_type, frequency)
        """
        nlp = self._load_spacy()
        doc = nlp(text)
        
        entities = []
        for ent in doc.ents:
            if entity_types is None or ent.label_ in entity_types:
                entities.append((ent.text, ent.label_))
        
        # Count frequencies
        entity_counter = Counter(entities)
        
        # Convert to list of (text, type, frequency) sorted by frequency
        result = [
            (text, ent_type, count) 
            for (text, ent_type), count in entity_counter.most_common()
        ]
        
        return result
    
    def extract_noun_phrases(self, text: str, top_n: int = 15) -> List[Tuple[str, int]]:
        """
        Extract noun phrases using spaCy.
        
        Args:
            text: Input text to extract noun phrases from
            top_n: Number of top noun phrases to return
            
        Returns:
            List of tuples (noun_phrase, frequency)
        """
        nlp = self._load_spacy()
        doc = nlp(text)
        
        # Extract noun chunks
        noun_phrases = [chunk.text.lower() for chunk in doc.noun_chunks]
        
        # Count frequencies
        phrase_counter = Counter(noun_phrases)
        
        return phrase_counter.most_common(top_n)


def extract_key_concepts(
    text: str,
    method: str = 'keybert',
    top_n: int = 10,
    **kwargs
) -> List[Tuple[str, float]]:
    """
    Main function to extract key concepts from text using the specified method.
    
    Args:
        text: Input text to extract concepts from
        method: Extraction method ('keybert', 'tfidf', 'yake', 'ner', 'noun_phrases', 'combined')
        top_n: Number of top concepts to extract
        **kwargs: Additional arguments for specific methods
        
    Returns:
        List of tuples (concept, score)
        
    Example:
        >>> text = "Machine learning is a subset of artificial intelligence..."
        >>> concepts = extract_key_concepts(text, method='keybert', top_n=5)
        >>> print(concepts)
    """
    extractor = ConceptExtractor()
    
    if method == 'keybert':
        return extractor.extract_with_keybert(text, top_n=top_n, **kwargs)
    
    elif method == 'tfidf':
        return extractor.extract_with_tfidf(text, top_n=top_n, **kwargs)
    
    elif method == 'yake':
        return extractor.extract_with_yake(text, top_n=top_n, **kwargs)
    
    elif method == 'ner':
        entities = extractor.extract_with_ner(text, **kwargs)
        # Convert to (text, score) format, using frequency as score
        return [(ent[0], float(ent[2])) for ent in entities[:top_n]]
    
    elif method == 'noun_phrases':
        phrases = extractor.extract_noun_phrases(text, top_n=top_n)
        # Convert to (text, score) format
        return [(phrase, float(count)) for phrase, count in phrases]
    
    elif method == 'combined':
        # Combine multiple methods for better results
        return _extract_combined(extractor, text, top_n, **kwargs)
    
    else:
        raise ValueError(f"Unknown method: {method}. Choose from 'keybert', 'tfidf', 'yake', 'ner', 'noun_phrases', 'combined'")


def _extract_combined(
    extractor: ConceptExtractor,
    text: str,
    top_n: int = 10,
    **kwargs
) -> List[Tuple[str, float]]:
    """
    Combine multiple extraction methods for better results.
    
    Args:
        extractor: ConceptExtractor instance
        text: Input text
        top_n: Number of top concepts to return
        
    Returns:
        List of tuples (concept, combined_score)
    """
    # Extract using multiple methods
    keybert_concepts = dict(extractor.extract_with_keybert(text, top_n=top_n * 2))
    tfidf_concepts = dict(extractor.extract_with_tfidf(text, top_n=top_n * 2))
    yake_concepts = dict(extractor.extract_with_yake(text, top_n=top_n * 2))
    
    # Normalize YAKE scores (lower is better, so invert)
    if yake_concepts:
        max_yake_score = max(yake_concepts.values())
        yake_concepts = {k: max_yake_score - v for k, v in yake_concepts.items()}
    
    # Combine scores with weights
    all_concepts = {}
    weights = {'keybert': 0.4, 'tfidf': 0.3, 'yake': 0.3}
    
    for concept, score in keybert_concepts.items():
        all_concepts[concept] = all_concepts.get(concept, 0) + score * weights['keybert']
    
    for concept, score in tfidf_concepts.items():
        all_concepts[concept] = all_concepts.get(concept, 0) + score * weights['tfidf']
    
    for concept, score in yake_concepts.items():
        all_concepts[concept] = all_concepts.get(concept, 0) + score * weights['yake']
    
    # Sort by combined score and return top_n
    sorted_concepts = sorted(all_concepts.items(), key=lambda x: x[1], reverse=True)
    return sorted_concepts[:top_n]


if __name__ == "__main__":
    # Example usage
    sample_text = """
    Machine learning is a subset of artificial intelligence that focuses on the development 
    of algorithms and statistical models that enable computer systems to improve their 
    performance on a specific task through experience. Deep learning, a subset of machine 
    learning, uses neural networks with multiple layers to progressively extract higher-level 
    features from raw input. Supervised learning involves training a model on labeled data, 
    where the correct output is known for each input. Unsupervised learning, on the other hand, 
    deals with unlabeled data and aims to find hidden patterns or structures. Reinforcement 
    learning is a type of machine learning where an agent learns to make decisions by 
    interacting with an environment and receiving rewards or penalties.
    """
    
    print("=== KeyBERT Extraction ===")
    concepts = extract_key_concepts(sample_text, method='keybert', top_n=5)
    for concept, score in concepts:
        print(f"{concept}: {score:.4f}")
    
    print("\n=== TF-IDF Extraction ===")
    concepts = extract_key_concepts(sample_text, method='tfidf', top_n=5)
    for concept, score in concepts:
        print(f"{concept}: {score:.4f}")
    
    print("\n=== YAKE Extraction ===")
    concepts = extract_key_concepts(sample_text, method='yake', top_n=5)
    for concept, score in concepts:
        print(f"{concept}: {score:.4f}")
    
    print("\n=== Combined Extraction ===")
    concepts = extract_key_concepts(sample_text, method='combined', top_n=5)
    for concept, score in concepts:
        print(f"{concept}: {score:.4f}")
