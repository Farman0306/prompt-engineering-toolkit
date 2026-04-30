# 🛠️ Prompt Engineering Toolkit

A complete toolkit for **prompt versioning, optimization, A/B testing, and management**. Automatically improve prompts using DSPy-inspired meta-prompting techniques.

## Architecture

```
┌─────────────────────────────────────────┐
│         Prompt Engineering Toolkit       │
├─────────────┬──────────────┬────────────┤
│  Templates  │  Optimizer   │ Versioning │
│  - Variables│  - Meta-prompt│ - Registry │
│  - Few-shot │  - Iterative │ - Scoring  │
│  - CoT      │  - Variants  │ - Rollback │
│  - Roles    │  - A/B test  │ - History  │
└─────────────┴──────────────┴────────────┘
         ↕              ↕
    PromptEvaluator    FastAPI
    (score, compare)   (REST API)
```

## Features

- **Template Engine** — Variables, few-shot examples, chain-of-thought, structured output
- **Auto-Optimization** — Meta-prompting to iteratively improve prompts
- **A/B Testing** — Compare prompt variants with statistical evaluation
- **Version Registry** — Track versions, scores, rollback to best
- **Built-in Patterns** — CoT, structured output, role-based prompts
- **REST API** — Register, render, and manage prompts via endpoints

## Quick Start

```bash
# Clone
git clone https://github.com/Farman0306/prompt-engineering-toolkit.git
cd prompt-engineering-toolkit

# Install
pip install -r requirements.txt

# Configure
cp .env.example .env

# Run API
uvicorn api.main:app --reload
```

## Usage

```python
from src.prompts import PromptTemplate, chain_of_thought
from src.optimizer import PromptOptimizer
from src.versioning import PromptRegistry

# Create template
prompt = PromptTemplate(
    name="classifier",
    template="Classify: {text}\nCategory:",
    system_prompt="Return only the category name.",
)
prompt.add_example("Great product!", "positive")
prompt.add_example("Awful service.", "negative")

# Render
result = prompt.render(text="I love it!")

# Version & track
registry = PromptRegistry()
registry.register(prompt, score=0.85)

# Optimize (requires LLM)
optimizer = PromptOptimizer(llm_fn=my_llm, eval_fn=my_scorer)
result = optimizer.optimize(prompt, test_cases)
```

## Project Structure

```
prompt-engineering-toolkit/
├── src/
│   ├── prompts/       # Template engine (variables, few-shot, patterns)
│   ├── optimizer/     # Auto-optimization via meta-prompting
│   ├── versioning/    # Version registry with score tracking
│   └── evaluation/    # A/B testing and evaluation
├── api/               # FastAPI REST endpoints
├── data/
│   ├── templates/     # Sample prompt templates
│   └── experiments/   # Version registry storage
├── configs/           # YAML configuration
├── tests/             # Unit tests
└── notebooks/         # Demo notebook
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/prompts` | Register a new prompt |
| POST | `/prompts/render` | Render a prompt with variables |
| GET | `/prompts` | List all prompts |
| GET | `/prompts/{name}/history` | Version history |
| GET | `/prompts/{name}/best` | Best performing version |

## License

MIT
