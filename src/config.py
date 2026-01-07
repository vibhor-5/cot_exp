"""Configuration module for reasoning model analysis project."""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()


class Config:
    """Central configuration for the project."""
    
    # API Configuration
    GEMINI_API_KEY: str = os.getenv('GEMINI_API_KEY', '')
    
    # Model Configuration
    MODEL_NAME: str = os.getenv('MODEL_NAME', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B')
    LOAD_IN_4BIT: bool = True
    
    # Check if running in Google Colab
    IS_COLAB: bool = 'COLAB_GPU' in os.environ or os.path.exists('/content')
    
    # Path Configuration
    if IS_COLAB:
        BASE_DIR = Path('/content/drive/MyDrive/reasoning_analysis')
        CACHE_DIR = BASE_DIR / 'models'
        DATA_DIR = BASE_DIR / 'data'
        RESULTS_DIR = BASE_DIR / 'results'
        ACTIVATIONS_DIR = BASE_DIR / 'activations'
        ATTENTION_DIR = BASE_DIR / 'attention'
        CHECKPOINTS_DIR = BASE_DIR / 'checkpoints'
    else:
        BASE_DIR = Path(__file__).parent.parent
        CACHE_DIR = BASE_DIR / 'model_cache'
        DATA_DIR = BASE_DIR / 'data'
        RESULTS_DIR = BASE_DIR / 'results'
        ACTIVATIONS_DIR = BASE_DIR / 'activations'
        ATTENTION_DIR = BASE_DIR / 'attention'
        CHECKPOINTS_DIR = BASE_DIR / 'checkpoints'
    
    # Analysis Configuration
    N_ROLLOUTS: int = int(os.getenv('N_ROLLOUTS', '5'))
    FLIP_CONFIDENCE_THRESHOLD: float = float(os.getenv('FLIP_CONFIDENCE_THRESHOLD', '0.7'))
    GRANULARITY: str = os.getenv('GRANULARITY', 'sentence')
    
    # Generation Configuration
    MAX_NEW_TOKENS: int = 512
    TEMPERATURE: float = 0.7
    BATCH_SIZE: int = 1  # For T4 GPU in Colab
    
    # Gemini Configuration
    GEMINI_MODEL: str = 'gemini-1.5-flash'
    GEMINI_RATE_LIMIT_PAUSE: float = 1.0  # Seconds between API calls
    
    # Memory Management
    SAVE_ACTIVATIONS_TO_DISK: bool = True
    CLEAR_CACHE_EVERY_N_SAMPLES: int = 10
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist."""
        for dir_path in [
            cls.DATA_DIR,
            cls.RESULTS_DIR,
            cls.ACTIVATIONS_DIR,
            cls.ATTENTION_DIR,
            cls.CHECKPOINTS_DIR,
            cls.CACHE_DIR
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def validate(cls) -> bool:
        """Validate configuration."""
        if not cls.GEMINI_API_KEY:
            print("Warning: GEMINI_API_KEY not set. Flip detection will not work.")
            return False
        return True
    
    @classmethod
    def print_config(cls):
        """Print current configuration."""
        print("=" * 60)
        print("CONFIGURATION")
        print("=" * 60)
        print(f"Environment: {'Google Colab' if cls.IS_COLAB else 'Local'}")
        print(f"Model: {cls.MODEL_NAME}")
        print(f"Quantization: {'4-bit' if cls.LOAD_IN_4BIT else 'Full precision'}")
        print(f"Base Directory: {cls.BASE_DIR}")
        print(f"Gemini API Key: {'Set' if cls.GEMINI_API_KEY else 'Not set'}")
        print(f"N Rollouts: {cls.N_ROLLOUTS}")
        print(f"Flip Confidence Threshold: {cls.FLIP_CONFIDENCE_THRESHOLD}")
        print(f"Granularity: {cls.GRANULARITY}")
        print("=" * 60)


# Create directories on import
Config.create_directories()
