# ChefBot: AI Recipe Chatbot

## Overview

ChefBot is a Streamlit web app that uses a local large language model (LLM) to generate creative fusion recipes from a list of ingredients. It also suggests ingredient substitutions using two similarity search methods, and supports follow-up questions about the generated recipe via an AI chat interface.

## Features

- **Recipe Generation** — Enter ingredients and select a cuisine style; the LLM generates a structured recipe (title, ingredients, instructions)
- **Save Recipe** — Download the generated recipe as a `.txt` file
- **Alternative Ingredient Finder** — Find substitutes for any ingredient using:
  - Direct cosine similarity search (brute-force, most accurate)
  - Approximate Nearest Neighbors via Annoy (faster)
- **AI Chat Follow-up** — Ask follow-up questions about the generated recipe in a conversational interface

## Tech Stack

| Component | Library |
|---|---|
| LLM | `Qwen/Qwen3-0.6B` (Hugging Face Transformers) |
| NLP Embeddings | spaCy `en_core_web_lg` |
| Similarity Search | Annoy (Spotify) + NumPy cosine similarity |
| UI | Streamlit |
| Data | pandas, gdown |

## Project Structure

```
├── RecipeBot.py           # Main app
├── processed_ingredients_with_id.csv  # Ingredient dataset for similarity search
└── requirements.txt                   # Python dependencies
```

## Setup

### Requirements
- Python 3.9 or later
- A C++ compiler (required by Annoy on Windows)

### Installation

**Option A — Conda + pip (recommended):**
```bash
conda create -n genai python=3.9 pytorch cpuonly spacy pandas numpy -c pytorch -c conda-forge -y
conda activate genai
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

**Option B — pip only:**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

### Run the App
```bash
streamlit run RecipeBot_Xiaofan_Guo.py
```

## Usage

1. Enter a comma-separated list of ingredients (e.g., `chicken, garlic, tomatoes`)
2. Select a cuisine style from the dropdown
3. Click **Generate Recipe** — the LLM will produce a creative fusion recipe
4. Optionally save the recipe with the **Save Recipe** button
5. Under **Find Alternative Ingredients**, type any ingredient and choose a search method to get 3 substitutes
6. Under **Ask About Your Recipe**, type follow-up questions (e.g., *"Can I use an air fryer?"*, *"How do I make it spicier?"*)

## Notes

- The LLM runs entirely on CPU; generation may take 30–60 seconds depending on hardware
- The ingredient dataset is auto-downloaded from Google Drive on first run if not present locally
- A `torch.autocast` patch is included for macOS CPU compatibility
