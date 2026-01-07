"""Example usage script demonstrating the full pipeline locally."""

import os
from pathlib import Path

# Set API key (you can also set this in .env file)
os.environ['GEMINI_API_KEY'] = 'your_api_key_here'

from src.config import Config
from src.data.loader import WorldModelsDataLoader
from src.models.deepseek_local import DeepSeekLocalModel
from src.analysis.gemini_rater import GeminiFlipDetector
from src.sampling.rollout_sampler import RolloutSampler
from src.analysis.attention_suppression import AttentionSuppressor
from src.visualization.plots import (
    plot_flip_distribution,
    plot_contradiction_types,
    plot_thought_anchor_impacts,
    generate_summary_report
)


def main():
    """Run the complete analysis pipeline."""
    
    print("\n" + "="*70)
    print("REASONING MODEL ANALYSIS - EXAMPLE PIPELINE")
    print("="*70 + "\n")
    
    Config.print_config()
    
    # Step 1: Load Data
    print("\n[Step 1] Loading dataset...")
    loader = WorldModelsDataLoader()
    binary_questions = loader.get_or_create_binary_dataset(force_reload=False)
    print(f"✓ Loaded {len(binary_questions)} binary questions")
    
    # Use a small subset for testing
    test_questions = binary_questions[:5]
    print(f"Using {len(test_questions)} questions for testing")
    
    # Step 2: Load Model (requires GPU)
    print("\n[Step 2] Loading model...")
    try:
        model = DeepSeekLocalModel(
            model_name=Config.MODEL_NAME,
            load_in_4bit=True
        )
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        print("\nNote: Model loading requires GPU. This example will mock the results.")
        print("To run full pipeline, use Google Colab with GPU.")
        return
    
    # Step 3: Generate Answers
    print("\n[Step 3] Generating answers...")
    results = model.batch_generate(
        [q['question'] for q in test_questions],
        max_new_tokens=256,
        temperature=0.7
    )
    print(f"✓ Generated {len(results)} responses")
    
    # Step 4: Detect Flips
    print("\n[Step 4] Detecting answer flips...")
    if not Config.GEMINI_API_KEY:
        print("✗ GEMINI_API_KEY not set. Skipping flip detection.")
        print("Set your API key in .env or at the top of this script.")
        return
    
    detector = GeminiFlipDetector(api_key=Config.GEMINI_API_KEY)
    rated_results = detector.batch_rate(
        results,
        checkpoint_path=str(Config.CHECKPOINTS_DIR / 'test_rated.json')
    )
    
    flipped_questions = detector.filter_flipped_questions(rated_results)
    print(f"✓ Found {len(flipped_questions)} flipped questions")
    
    # Step 5: Visualize Results
    print("\n[Step 5] Generating visualizations...")
    plot_flip_distribution(
        rated_results,
        save_path=str(Config.RESULTS_DIR / 'flip_distribution.png')
    )
    
    if len(flipped_questions) > 0:
        plot_contradiction_types(
            rated_results,
            save_path=str(Config.RESULTS_DIR / 'contradiction_types.png')
        )
    
    # Step 6: Sample Rollouts (if we have flips)
    if len(flipped_questions) > 0:
        print("\n[Step 6] Sampling rollouts...")
        sampler = RolloutSampler(
            model=model,
            n_samples=3,  # Reduced for testing
            capture_activations=True
        )
        
        rollouts_data = sampler.batch_sample_rollouts(
            questions=flipped_questions[:2],  # Just first 2
            save_path=str(Config.RESULTS_DIR / 'test_rollouts.json')
        )
        
        # Step 7: Attention Suppression
        print("\n[Step 7] Running ablation study...")
        suppressor = AttentionSuppressor(model=model)
        
        ablation_results = suppressor.ablation_study(
            rollouts_data=rollouts_data['questions'],
            granularity='sentence',
            save_path=str(Config.RESULTS_DIR / 'test_ablation.json')
        )
        
        # Visualize thought anchors
        plot_thought_anchor_impacts(
            ablation_results,
            top_n=5,
            save_path=str(Config.RESULTS_DIR / 'thought_anchors.png')
        )
        
        # Generate report
        generate_summary_report(
            rated_results,
            ablation_results=ablation_results,
            save_path=str(Config.RESULTS_DIR / 'test_report.txt')
        )
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print("="*70)
    print(f"\nResults saved to: {Config.RESULTS_DIR}")
    print("Check the generated plots and reports.")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
