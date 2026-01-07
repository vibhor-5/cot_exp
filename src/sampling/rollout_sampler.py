"""Multi-rollout sampling with activation capture.

This module provides functionality to generate multiple independent rollouts
for each question while capturing activations and attention weights.
"""

import torch
import json
from typing import Dict, List, Optional
from pathlib import Path

from src.config import Config


class RolloutSampler:
    """Sampler for generating multiple rollouts with activation capture."""
    
    def __init__(
        self,
        model,  # DeepSeekLocalModel instance
        n_samples: int = 5,
        capture_activations: bool = True
    ):
        """Initialize rollout sampler.
        
        Args:
            model: DeepSeekLocalModel instance
            n_samples: Number of rollouts per question
            capture_activations: Whether to capture activations
        """
        self.model = model
        self.n_samples = n_samples
        self.capture_activations = capture_activations
        
        # Ensure activation/attention directories exist
        Config.ACTIVATIONS_DIR.mkdir(parents=True, exist_ok=True)
        Config.ATTENTION_DIR.mkdir(parents=True, exist_ok=True)
    
    def sample_rollouts(
        self,
        question_data: Dict,
        temperature: float = 0.7,
        save_activations: bool = True
    ) -> List[Dict]:
        """Generate n independent rollouts for a question.
        
        Args:
            question_data: Question dict with 'question' field
            temperature: Sampling temperature for diversity
            save_activations: Whether to save activation tensors to disk
        
        Returns:
            List of rollout results
        """
        question = question_data.get('question', question_data.get('question_text', ''))
        question_id = question_data.get('question_id', 'unknown')
        
        rollouts = []
        
        print(f"\nSampling {self.n_samples} rollouts for question: {question_id}")
        print(f"Question: {question[:100]}...")
        
        for i in range(self.n_samples):
            print(f"  Rollout {i+1}/{self.n_samples}...", end=' ')
            
            try:
                # Generate with activations
                result = self.model.generate_with_reasoning(
                    question=question,
                    temperature=temperature,
                    capture_activations=self.capture_activations,
                    capture_attention=True
                )
                
                rollout_data = {
                    'rollout_id': i,
                    'question_id': question_id,
                    'question': question,
                    'reasoning': result['reasoning'],
                    'final_answer': result['final_answer'],
                    'full_output': result['generated_text'],
                    'input_length': result['input_length'],
                    'output_length': result['output_length'],
                    'tokens_generated': result['tokens_generated']
                }
                
                # Handle activations (save to disk due to size)
                if save_activations and 'activations' in result:
                    activation_path = Config.ACTIVATIONS_DIR / f"{question_id}_rollout_{i}.pt"
                    torch.save(result['activations'], activation_path)
                    rollout_data['activation_path'] = str(activation_path)
                
                # Handle attention weights
                if 'attention_weights' in result:
                    attention_path = Config.ATTENTION_DIR / f"{question_id}_rollout_{i}_attn.pt"
                    torch.save(result['attention_weights'], attention_path)
                    rollout_data['attention_path'] = str(attention_path)
                
                rollouts.append(rollout_data)
                print(f"✓ Answer: {result['final_answer']}")
                
            except Exception as e:
                print(f"✗ Error: {e}")
                rollouts.append({
                    'rollout_id': i,
                    'question_id': question_id,
                    'question': question,
                    'error': str(e),
                    'reasoning': '',
                    'final_answer': 'error'
                })
            
            # Clear memory after each rollout
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return rollouts
    
    def batch_sample_rollouts(
        self,
        questions: List[Dict],
        save_path: Optional[str] = None
    ) -> Dict:
        """Sample rollouts for multiple questions.
        
        Args:
            questions: List of question dictionaries
            save_path: Path to save results (optional)
        
        Returns:
            Dictionary containing:
                - questions: List of question data with rollouts
                - summary: Statistics
        """
        if save_path is None:
            save_path = Config.RESULTS_DIR / 'rollouts.json'
        else:
            save_path = Path(save_path)
        
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        all_rollouts = []
        
        print(f"\n{'='*60}")
        print(f"BATCH ROLLOUT SAMPLING")
        print(f"{'='*60}")
        print(f"Questions: {len(questions)}")
        print(f"Rollouts per question: {self.n_samples}")
        print(f"Total rollouts: {len(questions) * self.n_samples}")
        print(f"{'='*60}\n")
        
        for q_idx, q_data in enumerate(questions, 1):
            print(f"\n[Question {q_idx}/{len(questions)}]")
            
            rollouts = self.sample_rollouts(q_data)
            
            all_rollouts.append({
                'question_data': q_data,
                'rollouts': rollouts
            })
            
            # Save checkpoint after each question
            try:
                with open(save_path, 'w', encoding='utf-8') as f:
                    json.dump(all_rollouts, f, indent=2, default=str)
            except Exception as e:
                print(f"Warning: Could not save checkpoint: {e}")
        
        summary = {
            'total_questions': len(questions),
            'rollouts_per_question': self.n_samples,
            'total_rollouts': len(questions) * self.n_samples,
            'successful_rollouts': sum(
                sum(1 for r in q['rollouts'] if 'error' not in r)
                for q in all_rollouts
            )
        }
        
        result = {
            'questions': all_rollouts,
            'summary': summary
        }
        
        print(f"\n{'='*60}")
        print(f"ROLLOUT SAMPLING COMPLETE")
        print(f"{'='*60}")
        print(f"Total rollouts: {summary['total_rollouts']}")
        print(f"Successful: {summary['successful_rollouts']}")
        print(f"Saved to: {save_path}")
        print(f"{'='*60}\n")
        
        return result
