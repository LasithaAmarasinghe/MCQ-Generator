"""
RAG Pipeline Module

Complete Retrieval-Augmented Generation pipeline for MCQ generation.
Combines document processing, concept extraction, vector retrieval, and MCQ generation.
"""

from typing import List, Dict, Optional, Tuple
from document_processor import DocumentProcessor, preprocess_document
from concept_extractor import extract_key_concepts
from mcq_generator import MCQGenerator, generate_mcqs
from vector_store import VectorStore
import json


class RAGPipeline:
    """
    Complete RAG pipeline for extracting content and generating MCQs.
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        spacy_model: str = "en_core_web_sm"
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            embedding_model: Sentence transformer model for embeddings
            spacy_model: SpaCy model for NLP tasks
        """
        self.vector_store = VectorStore(model_name=embedding_model)
        self.doc_processor = DocumentProcessor(spacy_model=spacy_model)
        self.mcq_generator = MCQGenerator(spacy_model=spacy_model)
        self.documents = []
    
    def add_documents(
        self,
        texts: List[str],
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        metadata: Optional[List[Dict]] = None
    ):
        """
        Add documents to the RAG system.
        
        Args:
            texts: List of document texts
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            metadata: Optional metadata for each document
        """
        all_chunks = []
        all_metadata = []
        
        for i, text in enumerate(texts):
            # Preprocess and chunk document
            processed = preprocess_document(
                text,
                clean=True,
                chunk=True,
                chunk_size=chunk_size
            )
            
            chunks = processed['chunks']
            
            # Create metadata for each chunk
            for j, chunk in enumerate(chunks):
                all_chunks.append(chunk['text'])
                
                chunk_metadata = {
                    'doc_id': i,
                    'chunk_id': j,
                    'chunk_start': chunk.get('start_char', 0),
                    'chunk_end': chunk.get('end_char', 0)
                }
                
                # Add user-provided metadata
                if metadata and i < len(metadata):
                    chunk_metadata.update(metadata[i])
                
                all_metadata.append(chunk_metadata)
            
            # Store original document
            self.documents.append({
                'text': text,
                'processed': processed,
                'metadata': metadata[i] if metadata and i < len(metadata) else {}
            })
        
        # Add chunks to vector store
        self.vector_store.add_documents(all_chunks, all_metadata)
    
    def retrieve_relevant_content(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.3
    ) -> List[Dict[str, any]]:
        """
        Retrieve relevant content using vector similarity search.
        
        Args:
            query: Query text
            top_k: Number of top results to return
            score_threshold: Minimum similarity score
            
        Returns:
            List of relevant document chunks
        """
        results = self.vector_store.search(
            query,
            top_k=top_k,
            score_threshold=score_threshold
        )
        
        return results
    
    def extract_concepts_from_documents(
        self,
        method: str = 'combined',
        top_n: int = 20
    ) -> List[Tuple[str, float]]:
        """
        Extract key concepts from all documents.
        
        Args:
            method: Extraction method
            top_n: Number of concepts to extract
            
        Returns:
            List of (concept, score) tuples
        """
        all_text = ' '.join([doc['text'] for doc in self.documents])
        concepts = extract_key_concepts(all_text, method=method, top_n=top_n)
        return concepts
    
    def generate_mcqs_from_query(
        self,
        query: str,
        num_questions: int = 5,
        num_options: int = 4,
        retrieve_top_k: int = 3
    ) -> List[Dict[str, any]]:
        """
        Generate MCQs based on a query using RAG.
        
        Args:
            query: Topic or query to generate questions about
            num_questions: Number of questions to generate
            num_options: Number of answer options per question
            retrieve_top_k: Number of relevant chunks to retrieve
            
        Returns:
            List of MCQ dictionaries
        """
        # Retrieve relevant content
        relevant_chunks = self.retrieve_relevant_content(query, top_k=retrieve_top_k)
        
        if not relevant_chunks:
            print(f"No relevant content found for query: {query}")
            return []
        
        # Combine relevant chunks
        combined_text = ' '.join([chunk['document'] for chunk in relevant_chunks])
        
        # Generate MCQs
        mcqs = self.mcq_generator.generate_mcqs(
            combined_text,
            num_questions=num_questions,
            num_options=num_options
        )
        
        # Add source information to MCQs
        for mcq in mcqs:
            mcq['sources'] = [
                {
                    'text': chunk['document'][:100] + "...",
                    'score': chunk['score'],
                    'metadata': chunk['metadata']
                }
                for chunk in relevant_chunks
            ]
        
        return mcqs
    
    def generate_mcqs_from_documents(
        self,
        num_questions: int = 10,
        num_options: int = 4,
        question_types: Optional[List[str]] = None
    ) -> List[Dict[str, any]]:
        """
        Generate MCQs from all documents in the system.
        
        Args:
            num_questions: Total number of questions to generate
            num_options: Number of answer options per question
            question_types: Types of questions to generate
            
        Returns:
            List of MCQ dictionaries
        """
        all_mcqs = []
        questions_per_doc = max(1, num_questions // len(self.documents))
        
        for doc in self.documents:
            mcqs = self.mcq_generator.generate_mcqs(
                doc['text'],
                num_questions=questions_per_doc,
                num_options=num_options,
                question_types=question_types
            )
            
            # Add document metadata to MCQs
            for mcq in mcqs:
                mcq['source_metadata'] = doc['metadata']
            
            all_mcqs.extend(mcqs)
        
        # Trim to requested number
        return all_mcqs[:num_questions]
    
    def generate_concept_based_mcqs(
        self,
        concepts: Optional[List[str]] = None,
        num_questions_per_concept: int = 2,
        num_options: int = 4
    ) -> List[Dict[str, any]]:
        """
        Generate MCQs focused on specific concepts.
        
        Args:
            concepts: List of concepts to focus on (if None, extracts automatically)
            num_questions_per_concept: Number of questions per concept
            num_options: Number of answer options per question
            
        Returns:
            List of MCQ dictionaries
        """
        # Extract concepts if not provided
        if concepts is None:
            extracted_concepts = self.extract_concepts_from_documents(top_n=10)
            concepts = [concept for concept, score in extracted_concepts]
        
        all_mcqs = []
        
        for concept in concepts:
            # Retrieve content related to this concept
            mcqs = self.generate_mcqs_from_query(
                concept,
                num_questions=num_questions_per_concept,
                num_options=num_options,
                retrieve_top_k=3
            )
            all_mcqs.extend(mcqs)
        
        return all_mcqs
    
    def save_mcqs_to_file(
        self,
        mcqs: List[Dict[str, any]],
        filepath: str,
        format: str = 'json'
    ):
        """
        Save generated MCQs to a file.
        
        Args:
            mcqs: List of MCQ dictionaries
            filepath: Output file path
            format: Output format ('json' or 'text')
        """
        if format == 'json':
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(mcqs, f, indent=2, ensure_ascii=False)
        
        elif format == 'text':
            with open(filepath, 'w', encoding='utf-8') as f:
                for i, mcq in enumerate(mcqs, 1):
                    f.write(f"\n{'='*60}\n")
                    f.write(f"Question {i}\n")
                    f.write('='*60 + '\n')
                    f.write(self.mcq_generator.format_mcq(mcq, show_answer=True))
                    f.write('\n')
    
    def get_statistics(self) -> Dict[str, any]:
        """
        Get statistics about the RAG pipeline.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'num_documents': len(self.documents),
            'vector_store_stats': self.vector_store.get_stats(),
            'total_text_length': sum(len(doc['text']) for doc in self.documents)
        }


def create_rag_pipeline_from_files(
    filepaths: List[str],
    chunk_size: int = 500
) -> RAGPipeline:
    """
    Create a RAG pipeline from text files.
    
    Args:
        filepaths: List of file paths to read
        chunk_size: Size of text chunks
        
    Returns:
        Initialized RAG pipeline
    """
    pipeline = RAGPipeline()
    
    texts = []
    metadata = []
    
    for filepath in filepaths:
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
            texts.append(text)
            metadata.append({'source': filepath})
    
    pipeline.add_documents(texts, chunk_size=chunk_size, metadata=metadata)
    
    return pipeline


if __name__ == "__main__":
    # Example usage
    print("=== RAG Pipeline Demo ===\n")
    
    # Sample educational content
    sample_docs = [
        """
        Machine learning is a subset of artificial intelligence that enables systems to learn 
        and improve from experience without being explicitly programmed. It focuses on the 
        development of computer programs that can access data and use it to learn for themselves.
        The process of learning begins with observations or data, such as examples, direct 
        experience, or instruction, in order to look for patterns in data and make better 
        decisions in the future based on the examples that we provide.
        """,
        """
        Deep learning is part of a broader family of machine learning methods based on 
        artificial neural networks. Learning can be supervised, semi-supervised or unsupervised.
        Deep learning architectures such as deep neural networks, recurrent neural networks,
        and convolutional neural networks have been applied to fields including computer vision,
        speech recognition, natural language processing, and more.
        """
    ]
    
    # Initialize pipeline
    pipeline = RAGPipeline()
    
    # Add documents
    print("Adding documents to pipeline...")
    pipeline.add_documents(sample_docs, chunk_size=200)
    
    # Get statistics
    stats = pipeline.get_statistics()
    print(f"Pipeline Stats: {stats}\n")
    
    # Extract concepts
    print("Extracting key concepts...")
    concepts = pipeline.extract_concepts_from_documents(top_n=5)
    print("Top Concepts:")
    for concept, score in concepts:
        print(f"  - {concept}: {score:.4f}")
    
    # Generate MCQs from query
    print("\n" + "="*60)
    print("Generating MCQs for query: 'machine learning'")
    print("="*60)
    
    mcqs = pipeline.generate_mcqs_from_query(
        "machine learning",
        num_questions=3,
        num_options=4
    )
    
    for i, mcq in enumerate(mcqs, 1):
        print(f"\n{pipeline.mcq_generator.format_mcq(mcq, show_answer=True)}")
    
    print("\n" + "="*60)
    print(f"Generated {len(mcqs)} questions successfully!")
