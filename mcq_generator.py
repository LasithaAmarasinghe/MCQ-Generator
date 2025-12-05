"""
MCQ Generation Module

Generates multiple-choice questions from educational content using extracted concepts.
"""

from typing import List, Dict, Optional, Tuple
import random
import re
from concept_extractor import extract_key_concepts, ConceptExtractor
from document_processor import DocumentProcessor
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import wordnet
import spacy

# Download required NLTK data
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')
try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4')


class MCQGenerator:
    """
    Generates multiple-choice questions from text.
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        """
        Initialize the MCQ generator.
        
        Args:
            spacy_model: Name of the spaCy model to use
        """
        self.concept_extractor = ConceptExtractor(spacy_model)
        self.doc_processor = DocumentProcessor(spacy_model)
        self.nlp = None
        self.spacy_model_name = spacy_model
    
    def _load_spacy(self):
        """Lazy load spaCy model"""
        if self.nlp is None:
            try:
                self.nlp = spacy.load(self.spacy_model_name)
            except OSError:
                print(f"SpaCy model '{self.spacy_model_name}' not found.")
                return None
        return self.nlp
    
    def generate_mcqs(
        self,
        text: str,
        num_questions: int = 5,
        num_options: int = 4,
        question_types: Optional[List[str]] = None
    ) -> List[Dict[str, any]]:
        """
        Generate multiple-choice questions from text.
        
        Args:
            text: Source text
            num_questions: Number of questions to generate
            num_options: Number of answer options per question
            question_types: Types of questions to generate (e.g., ['definition', 'concept', 'blank'])
            
        Returns:
            List of MCQ dictionaries
        """
        if question_types is None:
            question_types = ['definition', 'concept', 'fill_blank']
        
        mcqs = []
        
        # Extract key concepts
        concepts = extract_key_concepts(text, method='combined', top_n=num_questions * 2)
        
        # Extract definitions
        definitions = self.doc_processor.extract_definitions(text)
        
        # Get sentences for context
        sentences = self.doc_processor.split_into_sentences(text)
        
        question_count = 0
        
        # Generate different types of questions
        for concept, score in concepts:
            if question_count >= num_questions:
                break
            
            # Randomly select question type
            q_type = random.choice(question_types)
            
            try:
                if q_type == 'definition' and definitions:
                    mcq = self._generate_definition_question(concept, definitions, text, num_options)
                elif q_type == 'fill_blank':
                    mcq = self._generate_fill_blank_question(concept, sentences, num_options)
                else:  # concept
                    mcq = self._generate_concept_question(concept, text, num_options)
                
                if mcq:
                    mcqs.append(mcq)
                    question_count += 1
            except Exception as e:
                print(f"Error generating question for '{concept}': {e}")
                continue
        
        return mcqs
    
    def _generate_definition_question(
        self,
        concept: str,
        definitions: List[Dict[str, str]],
        text: str,
        num_options: int
    ) -> Optional[Dict[str, any]]:
        """
        Generate a definition-based question.
        
        Args:
            concept: Key concept to ask about
            definitions: List of extracted definitions
            text: Source text
            num_options: Number of answer options
            
        Returns:
            MCQ dictionary or None
        """
        # Find definition containing the concept
        matching_def = None
        for defn in definitions:
            if concept.lower() in defn['term'].lower() or concept.lower() in defn['full_sentence'].lower():
                matching_def = defn
                break
        
        if not matching_def:
            return None
        
        question = f"What is {matching_def['term']}?"
        correct_answer = matching_def['definition']
        
        # Generate distractors
        distractors = self._generate_distractors(correct_answer, text, num_options - 1)
        
        # Combine and shuffle options
        options = [correct_answer] + distractors
        random.shuffle(options)
        
        correct_index = options.index(correct_answer)
        
        return {
            'question': question,
            'options': options,
            'correct_answer': correct_index,
            'correct_text': correct_answer,
            'type': 'definition',
            'concept': matching_def['term']
        }
    
    def _generate_fill_blank_question(
        self,
        concept: str,
        sentences: List[str],
        num_options: int
    ) -> Optional[Dict[str, any]]:
        """
        Generate a fill-in-the-blank question.
        
        Args:
            concept: Key concept to blank out
            sentences: List of sentences from the text
            num_options: Number of answer options
            
        Returns:
            MCQ dictionary or None
        """
        # Find sentence containing the concept
        concept_lower = concept.lower()
        matching_sentences = [s for s in sentences if concept_lower in s.lower()]
        
        if not matching_sentences:
            return None
        
        # Choose a random matching sentence
        sentence = random.choice(matching_sentences)
        
        # Replace the concept with blank
        # Use case-insensitive replacement while preserving original case in options
        pattern = re.compile(re.escape(concept), re.IGNORECASE)
        match = pattern.search(sentence)
        
        if not match:
            return None
        
        original_concept = match.group()
        question = pattern.sub("_____", sentence)
        correct_answer = original_concept
        
        # Generate distractors
        distractors = self._generate_word_distractors(correct_answer, num_options - 1)
        
        # Combine and shuffle options
        options = [correct_answer] + distractors
        random.shuffle(options)
        
        correct_index = options.index(correct_answer)
        
        return {
            'question': f"Fill in the blank: {question}",
            'options': options,
            'correct_answer': correct_index,
            'correct_text': correct_answer,
            'type': 'fill_blank',
            'concept': concept
        }
    
    def _generate_concept_question(
        self,
        concept: str,
        text: str,
        num_options: int
    ) -> Optional[Dict[str, any]]:
        """
        Generate a concept-based question.
        
        Args:
            concept: Key concept
            text: Source text
            num_options: Number of answer options
            
        Returns:
            MCQ dictionary or None
        """
        # Find sentences with the concept
        sentences = self.doc_processor.extract_sentences_with_keywords(
            text, [concept], context_sentences=1
        )
        
        if not sentences:
            return None
        
        context = sentences[0]['context']
        
        # Create question
        question = f"Which of the following best describes {concept}?"
        
        # Use the context as correct answer
        correct_answer = context[:200] + "..." if len(context) > 200 else context
        
        # Generate distractors
        distractors = self._generate_distractors(correct_answer, text, num_options - 1)
        
        # Combine and shuffle options
        options = [correct_answer] + distractors
        random.shuffle(options)
        
        correct_index = options.index(correct_answer)
        
        return {
            'question': question,
            'options': options,
            'correct_answer': correct_index,
            'correct_text': correct_answer,
            'type': 'concept',
            'concept': concept
        }
    
    def _generate_distractors(
        self,
        correct_answer: str,
        text: str,
        num_distractors: int
    ) -> List[str]:
        """
        Generate plausible distractors for a given answer.
        
        Args:
            correct_answer: The correct answer text
            text: Source text to draw distractors from
            num_distractors: Number of distractors to generate
            
        Returns:
            List of distractor strings
        """
        sentences = self.doc_processor.split_into_sentences(text)
        
        # Filter out sentences that are too similar to correct answer
        correct_words = set(word_tokenize(correct_answer.lower()))
        
        distractors = []
        for sentence in sentences:
            if sentence == correct_answer:
                continue
            
            # Calculate similarity (Jaccard similarity)
            sentence_words = set(word_tokenize(sentence.lower()))
            similarity = len(correct_words & sentence_words) / len(correct_words | sentence_words)
            
            # Keep sentences that are somewhat related but not too similar
            if 0.1 < similarity < 0.6:
                distractors.append(sentence)
        
        # If we don't have enough distractors, use random sentences
        if len(distractors) < num_distractors:
            remaining = [s for s in sentences if s not in distractors and s != correct_answer]
            distractors.extend(random.sample(remaining, min(num_distractors - len(distractors), len(remaining))))
        
        # Return random selection of distractors
        return random.sample(distractors, min(num_distractors, len(distractors)))
    
    def _generate_word_distractors(
        self,
        correct_word: str,
        num_distractors: int
    ) -> List[str]:
        """
        Generate word-level distractors using WordNet synonyms and related words.
        
        Args:
            correct_word: The correct word/phrase
            num_distractors: Number of distractors to generate
            
        Returns:
            List of distractor words
        """
        distractors = set()
        
        # Get words from the phrase
        words = word_tokenize(correct_word.lower())
        
        for word in words:
            if len(word) > 3:  # Focus on meaningful words
                # Get synonyms from WordNet
                for syn in wordnet.synsets(word):
                    for lemma in syn.lemmas():
                        if lemma.name() != word and '_' not in lemma.name():
                            distractors.add(lemma.name())
                    
                    # Also get related words
                    for related in syn.similar_tos():
                        for lemma in related.lemmas():
                            if '_' not in lemma.name():
                                distractors.add(lemma.name())
        
        # Convert to list and capitalize similar to correct word
        distractor_list = list(distractors)
        
        # Match capitalization style
        if correct_word[0].isupper():
            distractor_list = [d.capitalize() for d in distractor_list]
        
        # Return random selection
        if len(distractor_list) >= num_distractors:
            return random.sample(distractor_list, num_distractors)
        else:
            # If not enough distractors, add some generic ones
            generic = ['concept', 'element', 'component', 'system', 'process', 'method', 'technique']
            distractor_list.extend([g for g in generic if g not in distractor_list])
            return distractor_list[:num_distractors]
    
    def format_mcq(self, mcq: Dict[str, any], show_answer: bool = False) -> str:
        """
        Format an MCQ for display.
        
        Args:
            mcq: MCQ dictionary
            show_answer: Whether to show the correct answer
            
        Returns:
            Formatted string
        """
        output = []
        output.append(f"Q: {mcq['question']}\n")
        
        for i, option in enumerate(mcq['options']):
            prefix = chr(65 + i)  # A, B, C, D
            marker = " ✓" if show_answer and i == mcq['correct_answer'] else ""
            output.append(f"{prefix}) {option}{marker}")
        
        if show_answer:
            output.append(f"\nCorrect Answer: {chr(65 + mcq['correct_answer'])}")
            output.append(f"Type: {mcq['type']}")
        
        return '\n'.join(output)


def generate_mcqs(
    text: str,
    num_questions: int = 5,
    num_options: int = 4,
    question_types: Optional[List[str]] = None
) -> List[Dict[str, any]]:
    """
    Main function to generate MCQs from text.
    
    Args:
        text: Source text
        num_questions: Number of questions to generate
        num_options: Number of answer options per question
        question_types: Types of questions to generate
        
    Returns:
        List of MCQ dictionaries
    """
    generator = MCQGenerator()
    return generator.generate_mcqs(text, num_questions, num_options, question_types)


def display_mcqs(mcqs: List[Dict[str, any]], show_answers: bool = False):
    """
    Display MCQs in a formatted way.
    
    Args:
        mcqs: List of MCQ dictionaries
        show_answers: Whether to show correct answers
    """
    generator = MCQGenerator()
    
    for i, mcq in enumerate(mcqs, 1):
        print(f"\n{'='*60}")
        print(f"Question {i}")
        print('='*60)
        print(generator.format_mcq(mcq, show_answer=show_answers))


if __name__ == "__main__":
    # Example usage
    sample_text = """
    Machine learning is a subset of artificial intelligence that enables systems to learn 
    from data without being explicitly programmed. Deep learning uses neural networks with 
    multiple layers to extract features from data. Supervised learning involves training 
    models on labeled datasets where the correct output is known for each input. 
    Unsupervised learning deals with unlabeled data and aims to discover hidden patterns. 
    Reinforcement learning is a type of machine learning where an agent learns to make 
    decisions by interacting with an environment and receiving rewards or penalties.
    Neural networks consist of interconnected nodes organized in layers. The training process 
    involves adjusting weights through backpropagation to minimize error.
    """
    
    print("Generating MCQs from sample text...\n")
    
    mcqs = generate_mcqs(sample_text, num_questions=3, num_options=4)
    
    display_mcqs(mcqs, show_answers=True)
    
    print("\n" + "="*60)
    print("MCQ Generation Complete!")
    print(f"Generated {len(mcqs)} questions")
