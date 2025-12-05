"""
Quick Start Guide

This script demonstrates the simplest way to get started with the RAG MCQ system.
"""

from rag_pipeline import RAGPipeline

# Your educational content
my_notes = """
Photosynthesis is the process by which plants convert light energy into chemical energy.
It occurs in the chloroplasts of plant cells. The process requires carbon dioxide, water,
and sunlight. Chlorophyll is the green pigment that captures light energy. The overall
equation is: 6CO2 + 6H2O + light energy → C6H12O6 + 6O2. The process has two main stages:
the light-dependent reactions and the Calvin cycle (light-independent reactions). 
Light-dependent reactions occur in the thylakoid membranes and produce ATP and NADPH.
The Calvin cycle occurs in the stroma and uses ATP and NADPH to convert CO2 into glucose.
"""

# Step 1: Create the pipeline
print("Creating RAG pipeline...")
pipeline = RAGPipeline()

# Step 2: Add your notes
print("Adding your notes...")
pipeline.add_documents([my_notes])

# Step 3: Generate MCQs
print("\nGenerating MCQs...\n")
mcqs = pipeline.generate_mcqs_from_documents(num_questions=5, num_options=4)

# Step 4: Display the questions
print("="*70)
print(" YOUR GENERATED MCQs")
print("="*70)

for i, mcq in enumerate(mcqs, 1):
    print(f"\nQuestion {i}: {mcq['question']}")
    for j, option in enumerate(mcq['options']):
        print(f"  {chr(65+j)}) {option}")
    print(f"\nCorrect Answer: {chr(65 + mcq['correct_answer'])}")
    print("-"*70)

print("\n✓ Done! Generated", len(mcqs), "questions from your notes.")
