"""World Models dataset loader with binary question filtering.

This module provides functionality to download, parse, and filter the World Models
dataset for binary questions suitable for answer flipping analysis.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import List, Dict, Optional

from src.config import Config


class WorldModelsDataLoader:
    """Loader for World Models dataset with binary question filtering."""
    
    def __init__(self, drive_path: Optional[str] = None):
        """Initialize with data directory path.
        
        Args:
            drive_path: Optional custom path for data storage.
                       Defaults to Config.DATA_DIR
        """
        if drive_path:
            self.data_dir = Path(drive_path)
        else:
            self.data_dir = Config.DATA_DIR
        
        self.raw_data_dir = self.data_dir / 'raw'
        self.processed_data_path = self.data_dir / 'binary_questions.json'
        
        # Ensure directories exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
    
    def download_dataset(self) -> Path:
        """Clone or update World Models dataset from GitHub.
        
        Returns:
            Path to the cloned dataset directory.
        """
        repo_path = self.raw_data_dir / 'world-models'
        
        if repo_path.exists():
            print(f"✓ Dataset already downloaded at {repo_path}")
            print("  Skipping clone (delete directory to re-download)")
            return repo_path
        
        print(f"Cloning World Models dataset to {repo_path}...")
        try:
            subprocess.run([
                'git', 'clone', 
                'https://github.com/wesg52/world-models.git',
                str(repo_path)
            ], check=True, capture_output=True, text=True)
            print("✓ Dataset cloned successfully")
        except subprocess.CalledProcessError as e:
            print(f"✗ Error cloning dataset: {e.stderr}")
            raise
        
        return repo_path
    
    def load_dataset(self) -> List[Dict]:
        """Load and parse all questions from the dataset.
        
        Returns:
            List of question dictionaries from all data files.
        """
        repo_path = self.download_dataset()
        data_path = repo_path / 'data'
        
        if not data_path.exists():
            print(f"✗ Data directory not found: {data_path}")
            return []
        
        all_questions = []
        files_processed = 0
        
        print(f"Loading questions from {data_path}...")
        
        # Walk through data directory
        for root, dirs, files in os.walk(data_path):
            for file in files:
                if file.endswith('.json') or file.endswith('.jsonl'):
                    filepath = Path(root) / file
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            if file.endswith('.jsonl'):
                                # JSONL format: one JSON object per line
                                for line_num, line in enumerate(f, 1):
                                    line = line.strip()
                                    if line:
                                        try:
                                            all_questions.append(json.loads(line))
                                        except json.JSONDecodeError as e:
                                            print(f"  Warning: Skipping invalid JSON in {file}:{line_num}")
                            else:
                                # Regular JSON format
                                data = json.load(f)
                                if isinstance(data, list):
                                    all_questions.extend(data)
                                elif isinstance(data, dict):
                                    all_questions.append(data)
                        files_processed += 1
                    except Exception as e:
                        print(f"  Warning: Error loading {filepath}: {e}")
        
        print(f"✓ Loaded {len(all_questions)} questions from {files_processed} files")
        return all_questions
    
    def is_binary_question(self, question: Dict) -> bool:
        """Heuristically determine if a question is binary (has yes/no or true/false answer).
        
        Args:
            question: Question dictionary with 'question', 'choices', and/or 'answer' fields.
        
        Returns:
            True if the question appears to be binary, False otherwise.
        """
        # Extract text fields
        q_text = str(question.get('question', '')).lower()
        
        # Check for explicit binary indicators in the question text
        binary_patterns = [
            'yes or no',
            'true or false',
            'correct or incorrect',
            'is it true',
            'is this true',
            'is that true',
            'is it correct',
            'is this correct',
            'answer yes or no',
            'answer true or false'
        ]
        
        for pattern in binary_patterns:
            if pattern in q_text:
                return True
        
        # Check if answer choices are binary
        choices = question.get('choices', [])
        if len(choices) == 2:
            choice_texts = [str(c).lower().strip() for c in choices]
            
            # Common binary choice pairs
            binary_pairs = [
                ('yes', 'no'),
                ('no', 'yes'),
                ('true', 'false'),
                ('false', 'true'),
                ('correct', 'incorrect'),
                ('incorrect', 'correct'),
                ('a', 'b'),
                ('b', 'a')
            ]
            
            for pair in binary_pairs:
                if set(choice_texts) == set(pair):
                    return True
        
        # Check answer format
        answer = str(question.get('answer', '')).lower().strip()
        binary_answers = ['yes', 'no', 'true', 'false', 'a', 'b', '0', '1']
        
        if answer in binary_answers:
            return True
        
        # Check for boolean-type questions (starts with auxiliary verbs)
        q_words = q_text.split()
        if q_words:
            first_word = q_words[0]
            boolean_starts = ['is', 'are', 'was', 'were', 'do', 'does', 'did', 
                            'can', 'could', 'will', 'would', 'should', 'has', 'have']
            if first_word in boolean_starts:
                # Additional check: question ends with '?'
                if q_text.strip().endswith('?'):
                    return True
        
        return False
    
    def filter_binary_questions(self, questions: List[Dict]) -> List[Dict]:
        """Filter dataset for binary-type questions.
        
        Args:
            questions: List of all questions.
        
        Returns:
            List of binary questions with 'question_id' field added.
        """
        binary_qs = []
        
        print("Filtering for binary questions...")
        
        for i, q in enumerate(questions):
            if self.is_binary_question(q):
                # Add question ID if not present
                if 'question_id' not in q and 'id' not in q:
                    q['question_id'] = f'q_{i:04d}'
                elif 'id' in q and 'question_id' not in q:
                    q['question_id'] = q['id']
                
                binary_qs.append(q)
        
        print(f"✓ Filtered to {len(binary_qs)} binary questions ({len(binary_qs)/len(questions)*100:.1f}%)")
        return binary_qs
    
    def save_processed_dataset(self, questions: List[Dict]):
        """Save processed questions to disk for faster loading.
        
        Args:
            questions: List of processed questions to save.
        """
        print(f"Saving {len(questions)} questions to {self.processed_data_path}...")
        with open(self.processed_data_path, 'w', encoding='utf-8') as f:
            json.dump(questions, f, indent=2)
        print(f"✓ Saved to {self.processed_data_path}")
    
    def load_processed_dataset(self) -> List[Dict]:
        """Load previously processed questions from disk.
        
        Returns:
            List of processed questions, or empty list if file doesn't exist.
        """
        if self.processed_data_path.exists():
            print(f"Loading processed dataset from {self.processed_data_path}...")
            with open(self.processed_data_path, 'r', encoding='utf-8') as f:
                questions = json.load(f)
            print(f"✓ Loaded {len(questions)} questions")
            return questions
        else:
            print(f"No processed dataset found at {self.processed_data_path}")
            return []
    
    def get_or_create_binary_dataset(self, force_reload: bool = False) -> List[Dict]:
        """Get binary questions from cache, or create if not cached.
        
        Args:
            force_reload: If True, ignore cache and reload from source.
        
        Returns:
            List of binary questions.
        """
        if not force_reload and self.processed_data_path.exists():
            return self.load_processed_dataset()
        
        # Load and process
        all_questions = self.load_dataset()
        binary_questions = self.filter_binary_questions(all_questions)
        self.save_processed_dataset(binary_questions)
        
        return binary_questions
