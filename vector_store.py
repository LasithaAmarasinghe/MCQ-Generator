"""
Vector Store Module

Manages vector embeddings and similarity search for RAG pipeline.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle
import os


class VectorStore:
    """
    Simple vector store for document embeddings and similarity search.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the vector store.
        
        Args:
            model_name: Name of the sentence transformer model to use
        """
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None
        self.metadata = []
    
    def add_documents(
        self,
        texts: List[str],
        metadata: Optional[List[Dict]] = None
    ):
        """
        Add documents to the vector store.
        
        Args:
            texts: List of text documents
            metadata: Optional metadata for each document
        """
        if metadata is None:
            metadata = [{} for _ in texts]
        
        # Generate embeddings
        new_embeddings = self.model.encode(texts, show_progress_bar=True)
        
        # Store documents and embeddings
        self.documents.extend(texts)
        self.metadata.extend(metadata)
        
        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None
    ) -> List[Dict[str, any]]:
        """
        Search for similar documents.
        
        Args:
            query: Query text
            top_k: Number of top results to return
            score_threshold: Minimum similarity score (0-1)
            
        Returns:
            List of dictionaries with document, score, and metadata
        """
        if self.embeddings is None or len(self.documents) == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.model.encode([query])[0]
        
        # Calculate cosine similarity
        similarities = self._cosine_similarity(query_embedding, self.embeddings)
        
        # Get top k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            
            # Apply threshold if specified
            if score_threshold and score < score_threshold:
                continue
            
            results.append({
                'document': self.documents[idx],
                'score': score,
                'metadata': self.metadata[idx],
                'index': int(idx)
            })
        
        return results
    
    def _cosine_similarity(self, query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        """
        Calculate cosine similarity between query and document embeddings.
        
        Args:
            query_embedding: Query embedding vector
            doc_embeddings: Document embedding matrix
            
        Returns:
            Array of similarity scores
        """
        # Normalize vectors
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        doc_norms = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
        
        # Calculate cosine similarity
        similarities = np.dot(doc_norms, query_norm)
        
        return similarities
    
    def save(self, filepath: str):
        """
        Save the vector store to disk.
        
        Args:
            filepath: Path to save the vector store
        """
        data = {
            'documents': self.documents,
            'embeddings': self.embeddings,
            'metadata': self.metadata,
            'model_name': self.model.get_sentence_embedding_dimension()
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, filepath: str):
        """
        Load the vector store from disk.
        
        Args:
            filepath: Path to load the vector store from
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Vector store file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.documents = data['documents']
        self.embeddings = data['embeddings']
        self.metadata = data['metadata']
    
    def clear(self):
        """Clear all documents and embeddings from the store."""
        self.documents = []
        self.embeddings = None
        self.metadata = []
    
    def get_stats(self) -> Dict[str, any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'num_documents': len(self.documents),
            'embedding_dimension': self.embeddings.shape[1] if self.embeddings is not None else 0,
            'total_size_mb': self.embeddings.nbytes / (1024 * 1024) if self.embeddings is not None else 0
        }


class ChromaVectorStore:
    """
    Vector store using ChromaDB for more advanced features.
    Note: Requires chromadb to be installed.
    """
    
    def __init__(self, collection_name: str = "documents", persist_directory: Optional[str] = None):
        """
        Initialize ChromaDB vector store.
        
        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist the database
        """
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError("ChromaDB not installed. Install with: pip install chromadb")
        
        if persist_directory:
            self.client = chromadb.Client(Settings(
                persist_directory=persist_directory,
                anonymized_telemetry=False
            ))
        else:
            self.client = chromadb.Client()
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(
        self,
        texts: List[str],
        metadata: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None
    ):
        """
        Add documents to the ChromaDB collection.
        
        Args:
            texts: List of text documents
            metadata: Optional metadata for each document
            ids: Optional IDs for each document
        """
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(texts))]
        
        if metadata is None:
            metadata = [{} for _ in texts]
        
        self.collection.add(
            documents=texts,
            metadatas=metadata,
            ids=ids
        )
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict] = None
    ) -> List[Dict[str, any]]:
        """
        Search for similar documents in ChromaDB.
        
        Args:
            query: Query text
            top_k: Number of top results to return
            where: Optional metadata filter
            
        Returns:
            List of dictionaries with document, score, and metadata
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where
        )
        
        formatted_results = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                formatted_results.append({
                    'document': results['documents'][0][i],
                    'score': 1 - results['distances'][0][i],  # Convert distance to similarity
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'id': results['ids'][0][i]
                })
        
        return formatted_results
    
    def clear(self):
        """Clear all documents from the collection."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def get_stats(self) -> Dict[str, any]:
        """
        Get statistics about the collection.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'num_documents': self.collection.count(),
            'name': self.collection.name
        }


if __name__ == "__main__":
    # Example usage
    print("=== Simple Vector Store ===")
    
    # Create vector store
    vector_store = VectorStore()
    
    # Add sample documents
    documents = [
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning uses neural networks with multiple layers.",
        "Supervised learning requires labeled training data.",
        "Unsupervised learning finds patterns in unlabeled data.",
        "Reinforcement learning involves learning through rewards."
    ]
    
    metadata = [
        {"topic": "ML basics", "difficulty": "beginner"},
        {"topic": "Deep learning", "difficulty": "intermediate"},
        {"topic": "Supervised learning", "difficulty": "beginner"},
        {"topic": "Unsupervised learning", "difficulty": "intermediate"},
        {"topic": "Reinforcement learning", "difficulty": "advanced"}
    ]
    
    vector_store.add_documents(documents, metadata)
    
    # Search
    query = "What is neural network learning?"
    results = vector_store.search(query, top_k=3)
    
    print(f"\nQuery: {query}\n")
    for i, result in enumerate(results, 1):
        print(f"{i}. Score: {result['score']:.4f}")
        print(f"   Document: {result['document']}")
        print(f"   Metadata: {result['metadata']}\n")
    
    # Stats
    stats = vector_store.get_stats()
    print(f"Vector Store Stats: {stats}")
