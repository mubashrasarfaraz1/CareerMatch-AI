# CareerMatch AI

CareerMatch AI is a Streamlit application for AI-powered career guidance and
skill-gap analysis. It ranks career matches using a hybrid approach that combines
skill-profile overlap with a saved TF-IDF + LinearSVC pipeline, alongside a
skill dictionary, career reference profiles, and observed skill frequencies.

## Run locally

In the existing Anaconda environment on Windows:

```bash
conda activate base
python -m streamlit run app\app.py
```

The application expects the saved artifacts in `models/`. It does not retrain the
model or modify the datasets and notebooks.

## Optional Gemini assistant

Set a Gemini API key through either an environment variable or Streamlit secrets:

```bash
set GEMINI_API_KEY=your-key
set GEMINI_MODEL=gemini-3.5-flash-lite
```

For Streamlit secrets, copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and add the key. Never commit the secrets file.

The assistant sends only a minimized analysis summary after the user opts in.
It never sends the original resume or personal contact details. It uses
Gemini's Interactions API with `gemini-3.5-flash-lite`; the consented session
transcript is included for conversational continuity, and requests use
`store=False` rather than server-side conversation storage.

## Project structure

- `app/app.py`: Streamlit interface and session state
- `app/assets/`: locally bundled SVG illustrations used by the career pages
- `app/career_engine.py`: hybrid career ranking (skill-profile overlap + saved SVM model) and explanations
- `app/skill_engine.py`: skill extraction, gap analysis, and PDF reading
- `app/chatbot.py`: optional Gemini integration
- `app/report_generator.py`: in-memory PDF report generation
- `app/styles.css`: application styling

The interface uses a black, yellow, white, and soft-gray visual system. Career
illustrations are bundled locally; the app does not fetch external photography.
The model page's SVM confusion matrix is a separate evaluation artifact copied
from the notebook's saved group-held-out results; its total and accuracy are
checked against the saved model metadata and evaluation metrics before display.

## Important limitations

The saved model's 97.69% held-out accuracy is not a guarantee of real-world
career suitability. Hybrid ranking scores are relative rankings, not
probabilities. Skills are detected through text matching and do not verify
proficiency. Reference profiles represent historically mentioned skills, not
universal job requirements.
