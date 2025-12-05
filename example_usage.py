"""
Example Usage Script

Demonstrates how to use the RAG-based MCQ generation system.
"""

from rag_pipeline import RAGPipeline
from concept_extractor import extract_key_concepts
from mcq_generator import generate_mcqs, display_mcqs
from document_processor import preprocess_document


def example_1_basic_concept_extraction():
    """Example 1: Basic concept extraction from text"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Concept Extraction")
    print("="*70)
    
    text = """
    Artificial Intelligence (AI) is the simulation of human intelligence processes 
    by machines, especially computer systems. Machine learning is a subset of AI 
    that provides systems the ability to automatically learn and improve from experience.
    Deep learning is a subset of machine learning that uses neural networks with 
    multiple layers. Natural Language Processing (NLP) enables computers to understand,
    interpret, and generate human language.
    """
    
    print("\nExtracting key concepts using different methods:\n")
    
    # KeyBERT
    print("1. KeyBERT Method:")
    concepts = extract_key_concepts(text, method='keybert', top_n=5)
    for concept, score in concepts:
        print(f"   - {concept}: {score:.4f}")
    
    # TF-IDF
    print("\n2. TF-IDF Method:")
    concepts = extract_key_concepts(text, method='tfidf', top_n=5)
    for concept, score in concepts:
        print(f"   - {concept}: {score:.4f}")
    
    # Combined
    print("\n3. Combined Method:")
    concepts = extract_key_concepts(text, method='combined', top_n=5)
    for concept, score in concepts:
        print(f"   - {concept}: {score:.4f}")


def example_2_simple_mcq_generation():
    """Example 2: Simple MCQ generation without RAG"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Simple MCQ Generation")
    print("="*70)
    
    text = """
    Python is a high-level programming language known for its simplicity and readability.
    It was created by Guido van Rossum and first released in 1991. Python supports 
    multiple programming paradigms including procedural, object-oriented, and functional 
    programming. Python is widely used in web development, data science, machine learning,
    and automation. The language uses indentation to define code blocks, making it highly 
    readable. Python has a large standard library and an extensive ecosystem of third-party 
    packages available through PyPI (Python Package Index).
    """
    
    print("\nGenerating 3 MCQs from the text...\n")
    
    mcqs = generate_mcqs(text, num_questions=3, num_options=4)
    display_mcqs(mcqs, show_answers=True)


def example_3_rag_pipeline_basic():
    """Example 3: Basic RAG pipeline usage"""
    print("\n" + "="*70)
    print("EXAMPLE 3: RAG Pipeline - Basic Usage")
    print("="*70)
    
    # Sample documents
    documents = [
        """
        Supervised learning is a type of machine learning where the model is trained on 
        labeled data. The algorithm learns from training data that includes both input 
        features and corresponding output labels. Common supervised learning tasks include 
        classification and regression. Examples include email spam detection, image 
        recognition, and price prediction.
        """,
        """
        Unsupervised learning is a type of machine learning that looks for patterns in 
        data without pre-existing labels. The algorithm tries to find hidden structures 
        in unlabeled data. Common unsupervised learning tasks include clustering and 
        dimensionality reduction. Examples include customer segmentation, anomaly detection,
        and recommendation systems.
        """,
        """
        Reinforcement learning is a type of machine learning where an agent learns to 
        make decisions by performing actions in an environment to maximize cumulative reward.
        The agent learns through trial and error, receiving feedback in the form of rewards 
        or penalties. Applications include game playing, robotics, and autonomous vehicles.
        """
    ]
    
    # Initialize pipeline
    pipeline = RAGPipeline()
    
    # Add documents
    print("\n1. Adding documents to the pipeline...")
    pipeline.add_documents(documents, chunk_size=300)
    
    # Get statistics
    stats = pipeline.get_statistics()
    print(f"   Documents: {stats['num_documents']}")
    print(f"   Total chunks: {stats['vector_store_stats']['num_documents']}")
    
    # Extract concepts
    print("\n2. Extracting key concepts from all documents...")
    concepts = pipeline.extract_concepts_from_documents(top_n=8)
    print("   Top Concepts:")
    for concept, score in concepts[:5]:
        print(f"   - {concept}: {score:.4f}")
    
    # Generate MCQs
    print("\n3. Generating MCQs from all documents...")
    mcqs = pipeline.generate_mcqs_from_documents(num_questions=3, num_options=4)
    display_mcqs(mcqs, show_answers=True)


def example_4_rag_query_based():
    """Example 4: RAG pipeline with query-based retrieval"""
    print("\n" + "="*70)
    print("EXAMPLE 4: RAG Pipeline - Query-based MCQ Generation")
    print("="*70)
    
    # Comprehensive educational content
    documents = [
        """
        Neural networks are computing systems inspired by biological neural networks.
        They consist of interconnected nodes (neurons) organized in layers. The basic 
        structure includes an input layer, one or more hidden layers, and an output layer.
        Each connection between neurons has a weight that adjusts during training through
        a process called backpropagation. Neural networks excel at pattern recognition
        and can learn complex non-linear relationships in data.
        """,
        """
        Convolutional Neural Networks (CNNs) are specialized neural networks designed 
        for processing grid-like data such as images. CNNs use convolutional layers that
        apply filters to detect features like edges, textures, and patterns. They also
        use pooling layers to reduce spatial dimensions and fully connected layers for
        final classification. CNNs have revolutionized computer vision tasks.
        """,
        """
        Recurrent Neural Networks (RNNs) are designed to work with sequential data.
        Unlike feedforward networks, RNNs have connections that form cycles, allowing
        information to persist. This makes them suitable for tasks involving time series,
        natural language, and speech. Long Short-Term Memory (LSTM) networks are a 
        special type of RNN that can learn long-term dependencies.
        """
    ]
    
    # Initialize pipeline
    pipeline = RAGPipeline()
    pipeline.add_documents(documents, chunk_size=250)
    
    print("\n1. Pipeline initialized with 3 documents about neural networks")
    
    # Query-based MCQ generation
    queries = ["convolutional neural networks", "recurrent neural networks"]
    
    for query in queries:
        print(f"\n2. Generating MCQs for query: '{query}'")
        print("-" * 70)
        
        # Retrieve relevant content first
        relevant = pipeline.retrieve_relevant_content(query, top_k=2)
        print(f"\n   Found {len(relevant)} relevant chunks:")
        for i, chunk in enumerate(relevant, 1):
            print(f"   {i}. Score: {chunk['score']:.4f} - {chunk['document'][:80]}...")
        
        # Generate MCQs
        mcqs = pipeline.generate_mcqs_from_query(query, num_questions=2, num_options=4)
        print(f"\n   Generated {len(mcqs)} questions:\n")
        
        for mcq in mcqs:
            print(f"   Q: {mcq['question']}")
            for j, option in enumerate(mcq['options']):
                marker = " ✓" if j == mcq['correct_answer'] else ""
                print(f"   {chr(65+j)}) {option}{marker}")
            print()


def example_5_concept_based_mcqs():
    """Example 5: Generate MCQs based on extracted concepts"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Concept-Based MCQ Generation")
    print("="*70)
    
    document = """
    Data preprocessing is a crucial step in machine learning. It involves cleaning data
    by handling missing values, removing duplicates, and correcting errors. Feature scaling
    normalizes the range of features, which is important for algorithms like SVM and KNN.
    Feature encoding converts categorical variables into numerical format using techniques
    like one-hot encoding and label encoding. Data splitting divides the dataset into
    training, validation, and test sets to evaluate model performance. Cross-validation
    is a technique to assess how well a model generalizes to unseen data by training and
    testing on different subsets of data.
    """
    
    pipeline = RAGPipeline()
    pipeline.add_documents([document], chunk_size=200)
    
    print("\n1. Extracting key concepts from the document...")
    concepts = pipeline.extract_concepts_from_documents(method='combined', top_n=5)
    
    print("   Key Concepts Found:")
    concept_list = []
    for concept, score in concepts:
        print(f"   - {concept}: {score:.4f}")
        concept_list.append(concept)
    
    print("\n2. Generating MCQs for each concept...")
    mcqs = pipeline.generate_concept_based_mcqs(
        concepts=concept_list[:3],
        num_questions_per_concept=1,
        num_options=4
    )
    
    display_mcqs(mcqs, show_answers=True)


def example_6_document_processing():
    """Example 6: Document processing features"""
    print("\n" + "="*70)
    print("EXAMPLE 6: Document Processing Features")
    print("="*70)
    
    text = """
    Cloud computing is the delivery of computing services over the internet.
    It provides on-demand access to computing resources. Infrastructure as a Service
    (IaaS) provides virtualized computing resources. Platform as a Service (PaaS)
    offers a platform for developing applications. Software as a Service (SaaS)
    delivers software applications over the internet. Cloud computing offers benefits
    like scalability, cost-effectiveness, and accessibility.
    """
    
    print("\n1. Preprocessing document...")
    result = preprocess_document(text, clean=True, chunk=True, extract_definitions=True)
    
    print(f"\n   Sentences extracted: {len(result['sentences'])}")
    for i, sent in enumerate(result['sentences'][:3], 1):
        print(f"   {i}. {sent}")
    
    print(f"\n   Chunks created: {len(result['chunks'])}")
    for i, chunk in enumerate(result['chunks'][:2], 1):
        print(f"   Chunk {i}: {chunk['text'][:60]}...")
    
    print(f"\n   Definitions found: {len(result['definitions'])}")
    for defn in result['definitions']:
        print(f"   - {defn['term']}: {defn['definition']}")


def main():
    """Run all examples"""
    print("\n" + "="*70)
    print(" RAG-Based MCQ Generation System - Examples")
    print("="*70)
    
    examples = [
        ("Basic Concept Extraction", example_1_basic_concept_extraction),
        ("Simple MCQ Generation", example_2_simple_mcq_generation),
        ("RAG Pipeline Basic", example_3_rag_pipeline_basic),
        ("Query-Based MCQ Generation", example_4_rag_query_based),
        ("Concept-Based MCQs", example_5_concept_based_mcqs),
        ("Document Processing", example_6_document_processing)
    ]
    
    print("\nAvailable Examples:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"{i}. {name}")
    
    print("\nRunning all examples...\n")
    
    for name, example_func in examples:
        try:
            example_func()
        except Exception as e:
            print(f"\nError in {name}: {e}")
    
    print("\n" + "="*70)
    print(" All Examples Completed!")
    print("="*70)


if __name__ == "__main__":
    main()
