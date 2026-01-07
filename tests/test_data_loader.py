"""Unit tests for WorldModelsDataLoader."""

import json
import pytest
from pathlib import Path
from src.data.loader import WorldModelsDataLoader


class TestWorldModelsDataLoader:
    """Test suite for data loader functionality."""
    
    def test_is_binary_question_with_explicit_patterns(self):
        """Test binary question detection with explicit patterns."""
        loader = WorldModelsDataLoader()
        
        # Test explicit patterns
        assert loader.is_binary_question({'question': 'Answer yes or no: Is the sky blue?'})
        assert loader.is_binary_question({'question': 'True or false: Water is wet.'})
        assert loader.is_binary_question({'question': 'Is it true that 2+2=4?'})
    
    def test_is_binary_question_with_choices(self):
        """Test binary question detection with answer choices."""
        loader = WorldModelsDataLoader()
        
        # Test with binary choices
        assert loader.is_binary_question({
            'question': 'What is the answer?',
            'choices': ['yes', 'no']
        })
        assert loader.is_binary_question({
            'question': 'What is the answer?',
            'choices': ['true', 'false']
        })
        assert loader.is_binary_question({
            'question': 'What is the answer?',
            'choices': ['A', 'B']
        })
    
    def test_is_binary_question_with_answer(self):
        """Test binary question detection with answer field."""
        loader = WorldModelsDataLoader()
        
        # Test with binary answers
        assert loader.is_binary_question({'question': 'Some question?', 'answer': 'yes'})
        assert loader.is_binary_question({'question': 'Some question?', 'answer': 'true'})
        assert loader.is_binary_question({'question': 'Some question?', 'answer': 'no'})
    
    def test_is_binary_question_with_auxiliary_verbs(self):
        """Test binary question detection with auxiliary verb starts."""
        loader = WorldModelsDataLoader()
        
        # Test questions starting with auxiliary verbs
        assert loader.is_binary_question({'question': 'Is the sky blue?'})
        assert loader.is_binary_question({'question': 'Can birds fly?'})
        assert loader.is_binary_question({'question': 'Do cats meow?'})
    
    def test_is_not_binary_question(self):
        """Test that non-binary questions are correctly identified."""
        loader = WorldModelsDataLoader()
        
        # Test non-binary questions
        assert not loader.is_binary_question({
            'question': 'What is the capital of France?',
            'choices': ['Paris', 'London', 'Berlin', 'Madrid']
        })
        assert not loader.is_binary_question({
            'question': 'How many planets are in the solar system?',
            'answer': '8'
        })
    
    def test_filter_binary_questions(self):
        """Test filtering of binary questions from a dataset."""
        loader = WorldModelsDataLoader()
        
        questions = [
            {'question': 'Is water wet?', 'answer': 'yes'},
            {'question': 'What is 2+2?', 'answer': '4'},
            {'question': 'True or false: The Earth is flat.', 'answer': 'false'},
            {'question': 'What color is the sky?', 'choices': ['blue', 'green', 'red']},
            {'question': 'Can fish swim?', 'answer': 'yes'}
        ]
        
        binary_questions = loader.filter_binary_questions(questions)
        
        # Should get 3 binary questions
        assert len(binary_questions) == 3
        
        # Check that question IDs were added
        for q in binary_questions:
            assert 'question_id' in q or 'id' in q
    
    def test_save_and_load_processed_dataset(self, tmp_path):
        """Test saving and loading processed dataset."""
        loader = WorldModelsDataLoader(drive_path=str(tmp_path))
        
        test_questions = [
            {'question_id': 'q1', 'question': 'Is water wet?', 'answer': 'yes'},
            {'question_id': 'q2', 'question': 'Can birds fly?', 'answer': 'yes'}
        ]
        
        # Save
        loader.save_processed_dataset(test_questions)
        
        # Load
        loaded_questions = loader.load_processed_dataset()
        
        assert len(loaded_questions) == 2
        assert loaded_questions[0]['question_id'] == 'q1'
        assert loaded_questions[1]['question_id'] == 'q2'
    
    def test_load_processed_dataset_not_exists(self, tmp_path):
        """Test loading when processed dataset doesn't exist."""
        loader = WorldModelsDataLoader(drive_path=str(tmp_path))
        
        # Should return empty list
        questions = loader.load_processed_dataset()
        assert questions == []


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
