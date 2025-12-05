"""
Advanced Usage Example

Demonstrates advanced features like query-based MCQ generation,
concept extraction, and saving results to files.
"""

from rag_pipeline import RAGPipeline
from concept_extractor import extract_key_concepts
import json

# Multiple documents/chapters
chapter1 = """
Database Management Systems (DBMS) are software systems used to store, retrieve, and 
manage data. A relational database organizes data into tables with rows and columns.
SQL (Structured Query Language) is used to interact with relational databases. Primary 
keys uniquely identify each record in a table. Foreign keys establish relationships 
between tables. Normalization is the process of organizing data to reduce redundancy.
"""

chapter2 = """
NoSQL databases are designed for distributed data storage and handle unstructured data.
Types include document databases (MongoDB), key-value stores (Redis), column-family 
stores (Cassandra), and graph databases (Neo4j). NoSQL databases offer horizontal 
scalability and flexible schemas. They are suitable for big data and real-time applications.
ACID properties (Atomicity, Consistency, Isolation, Durability) ensure reliable transactions.
"""

chapter3 = """
Database indexing improves query performance by creating data structures that allow 
faster data retrieval. B-tree indexes are commonly used in relational databases.
Hash indexes provide O(1) lookup time for equality comparisons. Full-text indexes
enable efficient text searching. However, indexes consume storage space and slow down
write operations. Query optimization involves analyzing and improving query execution plans.
"""

# Initialize pipeline
pipeline = RAGPipeline()

# Add all chapters
print("="*70)
print("ADVANCED RAG MCQ GENERATION DEMO")
print("="*70)

print("\n1. Adding multiple chapters to the pipeline...")
pipeline.add_documents(
    texts=[chapter1, chapter2, chapter3],
    chunk_size=300,
    metadata=[
        {"chapter": "1", "topic": "DBMS Basics"},
        {"chapter": "2", "topic": "NoSQL Databases"},
        {"chapter": "3", "topic": "Database Performance"}
    ]
)

stats = pipeline.get_statistics()
print(f"   ✓ Added {stats['num_documents']} chapters")
print(f"   ✓ Created {stats['vector_store_stats']['num_documents']} chunks")

# Extract key concepts
print("\n2. Extracting key concepts from all chapters...")
concepts = pipeline.extract_concepts_from_documents(method='combined', top_n=10)
print("\n   Top Concepts:")
for concept, score in concepts[:7]:
    print(f"   - {concept} (score: {score:.3f})")

# Generate MCQs on specific topic using query
print("\n3. Generating MCQs on specific topic: 'NoSQL databases'")
print("-"*70)

topic_mcqs = pipeline.generate_mcqs_from_query(
    query="NoSQL databases",
    num_questions=3,
    num_options=4,
    retrieve_top_k=3
)

for i, mcq in enumerate(topic_mcqs, 1):
    print(f"\nQ{i}: {mcq['question']}")
    for j, option in enumerate(mcq['options']):
        marker = " ✓" if j == mcq['correct_answer'] else ""
        print(f"  {chr(65+j)}) {option}{marker}")

# Generate concept-based MCQs
print("\n\n4. Generating concept-based MCQs...")
print("-"*70)

concept_list = [c[0] for c in concepts[:3]]
concept_mcqs = pipeline.generate_concept_based_mcqs(
    concepts=concept_list,
    num_questions_per_concept=2,
    num_options=4
)

print(f"\n   ✓ Generated {len(concept_mcqs)} questions for concepts: {', '.join(concept_list)}")

# Save results to files
print("\n5. Saving MCQs to files...")

# Save all MCQs from chapters
all_mcqs = pipeline.generate_mcqs_from_documents(num_questions=10, num_options=4)

# Save as JSON
pipeline.save_mcqs_to_file(
    all_mcqs,
    filepath="c:\\Users\\ASUS\\Downloads\\RAG\\examples\\output_mcqs.json",
    format='json'
)
print("   ✓ Saved to output_mcqs.json")

# Save as text
pipeline.save_mcqs_to_file(
    all_mcqs,
    filepath="c:\\Users\\ASUS\\Downloads\\RAG\\examples\\output_mcqs.txt",
    format='text'
)
print("   ✓ Saved to output_mcqs.txt")

# Demonstrate retrieval
print("\n6. Testing semantic search...")
query = "What is database normalization?"
results = pipeline.retrieve_relevant_content(query, top_k=2)

print(f"\n   Query: '{query}'")
print("   Most relevant content:")
for i, result in enumerate(results, 1):
    print(f"\n   {i}. Similarity: {result['score']:.3f}")
    print(f"      {result['document'][:100]}...")

print("\n" + "="*70)
print("DEMO COMPLETE!")
print("="*70)
print(f"\nGenerated {len(all_mcqs)} MCQs total")
print("Check the output files for saved questions.")
