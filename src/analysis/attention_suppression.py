"""Attention suppression analysis for thought anchor identification.

This module implements attention suppression techniques to identify which
parts of the reasoning (thought anchors) actually influence the final answer.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np
from dataclasses import dataclass
import json
import re

from src.config import Config


@dataclass
class SuppressionResult:
    """Result of attention suppression experiment."""
    suppressed_text: str
    suppressed_indices: List[int]
    original_answer: str
    modified_answer: str
    answer_changed: bool
    impact_score: float
    output_probability_change: float


class AttentionSuppressor:
    """Attention suppression analyzer for finding thought anchors."""
    
    def __init__(self, model):
        """Initialize attention suppressor with local model.
        
        Args:
            model: DeepSeekLocalModel instance
        """
        self.model = model
    
    def suppress_token_attention(
        self,
        input_ids: torch.Tensor,
        token_indices: List[int],
        suppression_strength: float = 0.0,
        layer_indices: Optional[List[int]] = None
    ) -> torch.Tensor:
        """Suppress attention to specific tokens by modifying attention mask.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            token_indices: Which token positions to suppress
            suppression_strength: 0.0 = full suppression, 1.0 = no suppression
            layer_indices: Which layers to suppress (None = all)
        
        Returns:
            Modified output logits
        """
        # Create attention mask with suppression
        attention_mask = torch.ones_like(input_ids, dtype=torch.float)
        
        # Suppress specified tokens
        for idx in token_indices:
            if idx < attention_mask.size(1):
                attention_mask[0, idx] = suppression_strength
        
        # Run forward pass with modified attention
        with torch.no_grad():
            outputs = self.model.model(
                input_ids=input_ids.to(self.model.device),
                attention_mask=attention_mask.to(self.model.device)
            )
        
        return outputs.logits
    
    def find_thought_anchors(
        self,
        question: str,
        reasoning: str,
        original_answer: str,
        granularity: str = "sentence"
    ) -> Dict:
        """Identify which parts of reasoning affect the output.
        
        Args:
            question: Original question
            reasoning: Chain of thought
            original_answer: Original final answer
            granularity: "token", "sentence", or "clause"
        
        Returns:
            Dictionary containing:
                - anchors: List of anchor dictionaries
                - most_influential: Top influential segments
                - impact_matrix: Impact scores per segment
                - total_segments: Number of segments tested
        """
        # Reconstruct full prompt
        prompt = f"""Think step by step and answer the following question.

Question: {question}

Let's think through this carefully:
{reasoning}"""
        
        # Tokenize
        inputs = self.model.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs['input_ids'].to(self.model.device)
        
        # Get original output
        print(f"  Getting baseline output...")
        with torch.no_grad():
            original_logits = self.model.model(input_ids).logits
            original_probs = F.softmax(original_logits[:, -1, :], dim=-1)
            original_top_token = original_probs.argmax().item()
        
        # Segment reasoning based on granularity
        segments = self._segment_text(reasoning, granularity)
        
        if not segments:
            print(f"  Warning: No segments found")
            return {
                'anchors': [],
                'most_influential': [],
                'impact_matrix': np.array([]),
                'total_segments': 0
            }
        
        anchors = []
        impact_scores = []
        
        print(f"  Testing {len(segments)} segments...")
        
        for i, segment in enumerate(segments):
            if i % 10 == 0 and i > 0:
                print(f"    Progress: {i}/{len(segments)}")
            
            # Find token indices for this segment in the full prompt
            segment_start_idx = prompt.find(segment) 
            if segment_start_idx == -1:
                continue
            
            # Tokenize to find exact token positions
            prefix = prompt[:segment_start_idx]
            prefix_tokens = self.model.tokenizer(prefix, return_tensors="pt")['input_ids']
            segment_tokens = self.model.tokenizer(segment, return_tensors="pt")['input_ids']
            
            token_start = len(prefix_tokens[0])
            token_end = min(token_start + len(segment_tokens[0]), input_ids.size(1))
            token_indices = list(range(token_start, token_end))
            
            if not token_indices:
                continue
            
            # Suppress attention to these tokens
            try:
                suppressed_logits = self.suppress_token_attention(
                    input_ids=input_ids,
                    token_indices=token_indices,
                    suppression_strength=0.0  # Full suppression
                )
                
                # Calculate impact
                suppressed_probs = F.softmax(suppressed_logits[:, -1, :], dim=-1)
                
                # Measure probability change
                prob_change = torch.abs(original_probs - suppressed_probs).max().item()
                
                # Get new top answer
                suppressed_top_token = suppressed_probs.argmax().item()
                suppressed_answer = self.model.tokenizer.decode([suppressed_top_token])
                
                answer_changed = suppressed_top_token != original_top_token
                
                # Calculate impact score (0-1)
                impact_score = prob_change * (2.0 if answer_changed else 1.0)
                
                anchor = {
                    'text': segment,
                    'token_range': (token_start, token_end),
                    'impact_score': impact_score,
                    'causes_flip': answer_changed,
                    'probability_change': prob_change,
                    'suppressed_answer': suppressed_answer.strip()
                }
                
                anchors.append(anchor)
                impact_scores.append(impact_score)
                
            except Exception as e:
                print(f"    Warning: Error processing segment {i}: {e}")
                continue
        
        # Sort by impact
        sorted_anchors = sorted(anchors, key=lambda x: x['impact_score'], reverse=True)
        
        # Get most influential
        top_n = min(5, len(sorted_anchors))
        most_influential = [a['text'] for a in sorted_anchors[:top_n]]
        
        print(f"  ✓ Analysis complete: {len(anchors)} anchors found")
        if anchors:
            print(f"    Top impact score: {sorted_anchors[0]['impact_score']:.4f}")
            print(f"    Segments causing flip: {sum(1 for a in anchors if a['causes_flip'])}")
        
        return {
            'anchors': sorted_anchors,
            'most_influential': most_influential,
            'impact_matrix': np.array(impact_scores),
            'total_segments': len(segments)
        }
    
    def _segment_text(self, text: str, granularity: str) -> List[str]:
        """Segment text based on granularity.
        
        Args:
            text: Text to segment
            granularity: "sentence", "clause", or "token"
        
        Returns:
            List of text segments
        """
        if not text or not text.strip():
            return []
        
        if granularity == "sentence":
            # Split by periods, question marks, exclamation points
            sentences = re.split(r'[.!?]+', text)
            return [s.strip() for s in sentences if s.strip()]
        
        elif granularity == "clause":
            # Split by commas and conjunctions
            clauses = re.split(r'[,;]|(?:\sand\s)|(?:\sbut\s)|(?:\sor\s)|(?:\sso\s)', text)
            return [c.strip() for c in clauses if c.strip()]
        
        elif granularity == "token":
            # Return individual words
            return text.split()
        
        else:
            return [text]
    
    def ablation_study(
        self,
        rollouts_data: List[Dict],
        granularity: str = "sentence",
        save_path: Optional[str] = None
    ) -> List[Dict]:
        """Run systematic ablation study across all rollouts.
        
        Args:
            rollouts_data: List of rollout data from RolloutSampler
            granularity: Text segmentation granularity
            save_path: Where to save results (optional)
        
        Returns:
            List of ablation results
        """
        if save_path is None:
            save_path = Config.RESULTS_DIR / 'ablation_results.json'
        
        all_results = []
        
        print(f"\n{'='*60}")
        print(f"ABLATION STUDY")
        print(f"{'='*60}")
        print(f"Granularity: {granularity}")
        print(f"Questions: {len(rollouts_data)}")
        print(f"{'='*60}\n")
        
        for q_idx, q_data in enumerate(rollouts_data, 1):
            question = q_data['question_data'].get('question', '')
            question_id = q_data['question_data'].get('question_id', f'q_{q_idx}')
            
            print(f"\n[Question {q_idx}/{len(rollouts_data)}] ID: {question_id}")
            print(f"Question: {question[:100]}...")
            
            for rollout in q_data['rollouts']:
                if 'error' in rollout:
                    continue
                
                rollout_id = rollout['rollout_id']
                print(f"\n  Rollout {rollout_id}:")
                
                result = self.find_thought_anchors(
                    question=question,
                    reasoning=rollout['reasoning'],
                    original_answer=rollout['final_answer'],
                    granularity=granularity
                )
                
                result['question_id'] = question_id
                result['rollout_id'] = rollout_id
                result['original_answer'] = rollout['final_answer']
                all_results.append(result)
        
        # Save results
        if save_path:
            try:
                with open(save_path, 'w', encoding='utf-8') as f:
                    # Convert numpy arrays to lists for JSON serialization
                    saved_results = []
                    for r in all_results:
                        r_copy = r.copy()
                        if 'impact_matrix' in r_copy:
                            r_copy['impact_matrix'] = r_copy['impact_matrix'].tolist()
                        saved_results.append(r_copy)
                    json.dump(saved_results, f, indent=2)
                print(f"\n✓ Results saved to {save_path}")
            except Exception as e:
                print(f"\n✗ Error saving results: {e}")
        
        print(f"\n{'='*60}")
        print(f"ABLATION COMPLETE")
        print(f"{'='*60}")
        print(f"Total analyses: {len(all_results)}")
        print(f"{'='*60}\n")
        
        return all_results
