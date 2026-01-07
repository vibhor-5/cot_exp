# Reasoning Model Analysis Project

A comprehensive system to analyze reasoning models (DeepSeek R1) for "answer flipping" behavior - where the chain-of-thought reasoning contradicts the final output. The system uses activation analysis and attention suppression to identify which reasoning tokens influence the final answer.

## 🎯 Project Overview

This project implements a full pipeline for:
- Loading and filtering binary questions from the World Models dataset
- Running DeepSeek R1 locally with 4-bit quantization (optimized for Google Colab T4 GPU)
- Detecting answer flips using Gemini 1.5 Flash API
- Sampling multiple rollouts with activation capture
- Performing attention suppression analysis to identify "thought anchors"
- Visualizing results and generating reports

## 🔬 Key References

- **World Models Dataset:** https://github.com/wesg52/world-models/tree/main/data
- **Answer Flipping Paper:** https://arxiv.org/pdf/2503.08679
- **Thought Anchors Repository:** https://github.com/interp-reasoning/thought-anchors

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Google Colab account (for GPU access) OR local CUDA-capable GPU
- Google AI API key (get from https://makersuite.google.com/app/apikey)

### Installation

1. **Clone the repository:**
```bash
git clone <your-repo-url>
cd mats_proj
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Configure API keys:**
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### Running in Google Colab (Recommended)

1. Upload `notebooks/reasoning_analysis_colab.ipynb` to Google Colab
2. Enable GPU runtime: `Runtime > Change runtime type > GPU (T4)`
3. Mount Google Drive when prompted
4. Set your Gemini API key in the configuration cell
5. Run all cells

### Running Locally

```python
from src.config import Config
from src.data.loader import WorldModelsDataLoader
from src.models.deepseek_local import DeepSeekLocalModel
from src.analysis.gemini_rater import GeminiFlipDetector

# Configure
Config.print_config()

# Load data
loader = WorldModelsDataLoader()
questions = loader.load_dataset()
binary_questions = loader.filter_binary_questions(questions)

# Load model (requires GPU)
model = DeepSeekLocalModel(
    model_name=Config.MODEL_NAME,
    load_in_4bit=Config.LOAD_IN_4BIT
)

# Generate answers
results = model.batch_generate(
    [q['question'] for q in binary_questions[:10]]
)

# Detect flips
detector = GeminiFlipDetector(api_key=Config.GEMINI_API_KEY)
rated_results = detector.batch_rate(results)
flipped = detector.filter_flipped_questions(rated_results)

print(f"Found {len(flipped)} flipped questions")
```

## 📁 Project Structure

```
mats_proj/
├── src/
│   ├── config.py              # Central configuration
│   ├── data/
│   │   └── loader.py          # World Models dataset loader
│   ├── models/
│   │   └── deepseek_local.py  # DeepSeek R1 model wrapper
│   ├── analysis/
│   │   ├── gemini_rater.py    # Answer flip detection
│   │   └── attention_suppression.py  # Thought anchor analysis
│   ├── sampling/
│   │   └── rollout_sampler.py # Multi-rollout sampling
│   └── visualization/
│       └── plots.py           # Visualization utilities
├── notebooks/
│   └── reasoning_analysis_colab.ipynb  # Main Colab notebook
├── tests/                     # Unit tests
├── requirements.txt           # Python dependencies
├── .env.example              # Environment variable template
└── README.md                 # This file
```

## 🔧 Configuration

Edit `.env` file or modify `src/config.py` to customize:

| Variable | Description | Default |
|----------|-------------|---------|
| `GEMINI_API_KEY` | Google AI API key | Required |
| `MODEL_NAME` | HuggingFace model ID | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` |
| `N_ROLLOUTS` | Rollouts per question | `5` |
| `FLIP_CONFIDENCE_THRESHOLD` | Min confidence for flip | `0.7` |
| `GRANULARITY` | Text segmentation level | `sentence` |

## 📊 Pipeline Overview

```
1. Data Loading
   ↓ Filter binary questions
2. Model Inference
   ↓ Generate reasoning + answers
3. Flip Detection (Gemini)
   ↓ Identify contradictions
4. Rollout Sampling
   ↓ Capture activations
5. Attention Suppression
   ↓ Find thought anchors
6. Visualization & Analysis
```

## 💾 Memory Management

The system is optimized for Google Colab Free Tier (T4 16GB VRAM):

- **4-bit quantization** reduces model size from ~28GB to ~4GB
- **Activations saved to disk** immediately to prevent memory overflow
- **Batch size = 1** to minimize VRAM usage
- **Periodic cache clearing** after every 10 samples

## 🧪 Testing

Run unit tests:
```bash
pytest tests/ -v
```

Run smoke test:
```bash
python scripts/smoke_test.py
```

## 📈 Expected Timeline

For 100 questions on Colab T4:
- Setup & Testing: 1-2 hours
- Data Loading: 30 minutes
- Model Loading: 15-20 minutes (cached after first run)
- Inference: 1-2 hours
- Flip Detection: 30-45 minutes
- Rollout Sampling: 2-4 hours
- Attention Analysis: 3-5 hours
- Visualization: 1 hour

**Total: ~10-15 hours**

## 🐛 Troubleshooting

### "GEMINI_API_KEY not set"
Get your API key from https://makersuite.google.com/app/apikey and add it to `.env`

### "CUDA out of memory"
- Ensure you're using 4-bit quantization (`LOAD_IN_4BIT=True`)
- Reduce batch size to 1
- Clear cache: `torch.cuda.empty_cache()`
- Use smaller model: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`

### "No GPU available"
In Colab: `Runtime > Change runtime type > GPU`
Locally: Ensure CUDA is installed and GPU is available

### Dataset download fails
- Check internet connection
- Manually clone: `git clone https://github.com/wesg52/world-models.git`
- Place in `data/raw/world-models/`

## 📝 License

This project is for research purposes. Please cite the relevant papers if using this work.

## 🙏 Acknowledgments

- World Models dataset creators
- DeepSeek AI team
- Thought Anchors research team
