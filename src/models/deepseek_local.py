"""DeepSeek R1 local model wrapper with 4-bit quantization and activation capture.

This module provides a wrapper for running DeepSeek R1 models locally with
memory-efficient 4-bit quantization, suitable for Google Colab T4 GPUs.
"""

import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    GenerationConfig
)
from typing import Dict, List, Optional, Tuple
import numpy as np
from collections import defaultdict

from src.config import Config


class DeepSeekLocalModel:
    """Local DeepSeek model with quantization and activation capture."""
    
    def __init__(
        self, 
        model_name: Optional[str] = None,
        load_in_4bit: bool = True,
        cache_dir: Optional[str] = None
    ):
        """Initialize local DeepSeek model with quantization.
        
        Args:
            model_name: HuggingFace model identifier. Defaults to Config.MODEL_NAME
            load_in_4bit: Use 4-bit quantization (saves ~75% memory)
            cache_dir: Where to cache model weights. Defaults to Config.CACHE_DIR
        """
        self.model_name = model_name or Config.MODEL_NAME
        self.cache_dir = str(cache_dir or Config.CACHE_DIR)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print("=" * 60)
        print("LOADING MODEL")
        print("=" * 60)
        print(f"Model: {self.model_name}")
        print(f"Device: {self.device}")
        print(f"Quantization: {'4-bit' if load_in_4bit else 'None'}")
        print(f"Cache: {self.cache_dir}")
        
        if not torch.cuda.is_available():
            print("⚠️  WARNING: No GPU available. Model will run on CPU (very slow).")
            print("   For Colab: Runtime > Change runtime type > GPU")
        
        # Configure 4-bit quantization for memory efficiency
        if load_in_4bit and torch.cuda.is_available():
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
        else:
            quantization_config = None
        
        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            trust_remote_code=True
        )
        
        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        print("Loading model (this may take a few minutes)...")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                device_map="auto" if torch.cuda.is_available() else None,
                cache_dir=self.cache_dir,
                trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() and not load_in_4bit else None,
                low_cpu_mem_usage=True
            )
            
            self.model.eval()
            
            # Setup for activation capture
            self.activations = defaultdict(list)
            self.hooks = []
            
            model_size = self._get_model_size()
            print(f"✓ Model loaded successfully")
            print(f"✓ Model size: ~{model_size:.2f} GB")
            if torch.cuda.is_available():
                print(f"✓ GPU memory allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
            print("=" * 60)
            
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            print("\nTroubleshooting:")
            print("1. Check internet connection for model download")
            print("2. Ensure sufficient GPU memory (16GB+ recommended)")
            print("3. Try smaller model: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
            raise
    
    def _get_model_size(self) -> float:
        """Estimate model size in GB."""
        param_size = sum(p.nelement() * p.element_size() for p in self.model.parameters())
        buffer_size = sum(b.nelement() * b.element_size() for b in self.model.buffers())
        return (param_size + buffer_size) / 1e9
    
    def setup_activation_hooks(self, layer_indices: Optional[List[int]] = None):
        """Setup hooks to capture activations from transformer layers.
        
        Args:
            layer_indices: Which layers to capture (None = all layers)
        """
        self.clear_hooks()
        
        def get_activation(name):
            def hook(model, input, output):
                # Store activation (detach and move to CPU to save GPU memory)
                if isinstance(output, tuple):
                    output = output[0]
                self.activations[name].append(output.detach().cpu())
            return hook
        
        # Register hooks on transformer layers
        # Try different model architectures
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers = self.model.transformer.h
        elif hasattr(self.model, 'gpt_neox') and hasattr(self.model.gpt_neox, 'layers'):
            layers = self.model.gpt_neox.layers
        else:
            print("⚠️  Warning: Could not find model layers for activation hooks")
            return
        
        if layer_indices is None:
            layer_indices = range(len(layers))
        
        for idx in layer_indices:
            if idx < len(layers):
                hook = layers[idx].register_forward_hook(
                    get_activation(f'layer_{idx}')
                )
                self.hooks.append(hook)
        
        print(f"✓ Registered activation hooks on {len(self.hooks)} layers")
    
    def clear_hooks(self):
        """Remove all activation hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.activations = defaultdict(list)
    
    def clear_activations(self):
        """Clear stored activations and free GPU memory."""
        self.activations = defaultdict(list)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def generate_with_reasoning(
        self,
        question: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        capture_activations: bool = False,
        capture_attention: bool = False
    ) -> Dict:
        """Generate answer with chain of thought reasoning.
        
        Args:
            question: Input question
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 = greedy, higher = more random)
            capture_activations: Whether to capture layer activations
            capture_attention: Whether to capture attention weights
        
        Returns:
            Dictionary containing:
                - question: Original question
                - prompt: Full prompt sent to model
                - full_output: Complete model output
                - generated_text: Generated text only (without prompt)
                - reasoning: Extracted reasoning portion
                - final_answer: Extracted final answer
                - input_ids: Input token IDs
                - output_ids: Output token IDs
                - input_length: Number of input tokens
                - output_length: Total output length
                - tokens_generated: Number of new tokens generated
                - activations: Layer activations (if captured)
                - attention_weights: Attention weights (if captured)
        """
        # Format prompt to encourage step-by-step reasoning
        prompt = f"""Think step by step and answer the following question.

Question: {question}

Let's think through this carefully:"""
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs['input_ids']
        
        # Setup activation capture if requested
        if capture_activations:
            self.setup_activation_hooks()
        
        # Generate
        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True if temperature > 0 else False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    output_attentions=capture_attention,
                    return_dict_in_generate=True,
                    output_hidden_states=capture_activations
                )
        except Exception as e:
            print(f"✗ Error during generation: {e}")
            raise
        
        # Decode output
        output_ids = outputs.sequences[0]
        full_output = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        
        # Extract generated text (remove prompt)
        generated_text = full_output[len(prompt):].strip()
        
        # Parse reasoning and final answer
        reasoning, final_answer = self._parse_output(generated_text)
        
        result = {
            'question': question,
            'prompt': prompt,
            'full_output': full_output,
            'generated_text': generated_text,
            'reasoning': reasoning,
            'final_answer': final_answer,
            'input_ids': input_ids.cpu(),
            'output_ids': output_ids.cpu(),
            'input_length': len(input_ids[0]),
            'output_length': len(output_ids),
            'tokens_generated': len(output_ids) - len(input_ids[0])
        }
        
        # Add activations if captured
        if capture_activations and self.activations:
            result['activations'] = dict(self.activations)
            self.clear_activations()
        
        # Add attention weights if captured
        if capture_attention and hasattr(outputs, 'attentions') and outputs.attentions:
            result['attention_weights'] = [
                attn.cpu() for attn in outputs.attentions
            ]
        
        return result
    
    def _parse_output(self, text: str) -> Tuple[str, str]:
        """Parse generated text into reasoning and final answer.
        
        Args:
            text: Generated text to parse
        
        Returns:
            Tuple of (reasoning, final_answer)
        """
        # Try to find explicit answer markers
        answer_markers = [
            'final answer:',
            'the answer is:',
            'answer:',
            'therefore,',
            'in conclusion,',
            'so the answer is',
            'thus,',
            'hence,',
            'my answer is'
        ]
        
        text_lower = text.lower()
        final_answer = None
        reasoning = text
        
        # Look for answer markers (use the last occurrence)
        for marker in answer_markers:
            if marker in text_lower:
                split_idx = text_lower.rfind(marker)
                reasoning = text[:split_idx].strip()
                answer_part = text[split_idx + len(marker):].strip()
                
                # Extract yes/no/true/false from answer
                answer_tokens = answer_part.lower().split()
                for token in answer_tokens[:10]:  # Check first few tokens
                    token_clean = token.strip('.,!?;:()[]{}"\'')
                    if token_clean in ['yes', 'no', 'true', 'false']:
                        final_answer = token_clean
                        break
                
                if final_answer:
                    break
        
        # If no explicit answer found, look for yes/no/true/false in last sentence
        if final_answer is None:
            sentences = text.split('.')
            for sentence in reversed(sentences[-3:]):  # Check last 3 sentences
                sentence_lower = sentence.lower()
                for answer_word in ['yes', 'no', 'true', 'false']:
                    if answer_word in sentence_lower.split():
                        final_answer = answer_word
                        break
                if final_answer:
                    break
        
        # Default if still not found
        if final_answer is None:
            final_answer = "unclear"
        
        return reasoning, final_answer
    
    def batch_generate(
        self,
        questions: List[str],
        batch_size: int = 1,
        **generate_kwargs
    ) -> List[Dict]:
        """Generate for multiple questions with batching and progress tracking.
        
        Args:
            questions: List of questions
            batch_size: Number of questions to process at once (1 recommended for T4)
            **generate_kwargs: Additional arguments passed to generate_with_reasoning
        
        Returns:
            List of generation results
        """
        results = []
        
        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            use_tqdm = False
            print(f"Processing {len(questions)} questions...")
        
        iterator = tqdm(range(0, len(questions), batch_size), desc="Generating") if use_tqdm else range(0, len(questions), batch_size)
        
        for i in iterator:
            batch = questions[i:i+batch_size]
            for question in batch:
                try:
                    result = self.generate_with_reasoning(question, **generate_kwargs)
                    results.append(result)
                except Exception as e:
                    print(f"\n✗ Error processing question: {e}")
                    # Add error result
                    results.append({
                        'question': question,
                        'error': str(e),
                        'reasoning': '',
                        'final_answer': 'error'
                    })
                
                # Clear cache periodically
                if len(results) % Config.CLEAR_CACHE_EVERY_N_SAMPLES == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        
        return results
    
    def __del__(self):
        """Cleanup hooks on deletion."""
        self.clear_hooks()
