# Email AI Agent

A Flask-based Email AI Agent that classifies email text, generates smart replies (local template or LLM), supports voice input/output, and tracks analytics with feedback-based learning.

## Features

- Email classification: `urgent`, `work`, `personal`, `spam`
- Smart reply generation
  - Local smart template mode
  - Real LLM mode (OpenAI / Groq / Gemini via API key)
- Voice input (browser speech recognition)
- Voice output (speech synthesis)
- Feedback loop
  - 👍 correct
  - 👎 wrong (with corrected label)
- Analytics dashboard
  - Prediction counts
  - Feedback accuracy trend
  - LLM token and estimated cost tracking

## Project Structure

- `app.py` - Flask backend and core logic
- `model.py` - model training script
- `emails.csv` - training dataset
- `model.pkl`, `vectorizer.pkl` - trained artifacts
- `templates/` - HTML templates
- `static/style.css` - UI styling
- `.env.example` - environment variable template

## Requirements

- Python 3.10+
- pip

## Setup

1. Create and activate virtual environment (if not already):

```powershell
cd "C:\Users\Admin\OneDrive\Desktop\meta ai project\email_openenv_project"
python -m venv ..\.venv
& "..\.venv\Scripts\Activate.ps1"
```

2. Install dependencies:

```powershell
pip install flask pandas scikit-learn
```

3. (Optional) LLM provider packages are not required because this project uses HTTP requests directly.

4. Train model artifacts (if needed):

```powershell
python model.py
```

## Run

Use the project virtual environment Python:

```powershell
& "C:/Users/Admin/OneDrive/Desktop/meta ai project/.venv/Scripts/python.exe" app.py
```

Open in browser:

- `http://127.0.0.1:5000`
- Analytics: `http://127.0.0.1:5000/analytics`

## LLM Setup (Optional)

1. Copy `.env.example` to `.env`.
2. Add your API keys.
3. Restart app.

Supported keys:

- `OPENAI_API_KEY`, `OPENAI_MODEL`
- `GROQ_API_KEY`, `GROQ_MODEL`
- `GEMINI_API_KEY`, `GEMINI_MODEL`
- `LLM_PROVIDER`

## Notes

- `.env` is ignored by git.
- Cost values in analytics are estimates based on configured per-1M token rates.
