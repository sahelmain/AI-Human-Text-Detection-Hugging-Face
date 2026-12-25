# Streamlit launch checklist

1. Set the working directory to the repository root. Install `requirements.txt` and run `python -m unittest discover -v`.
2. Keep `models/`, `text_pipeline.py`, `utils.py` and `historical_results.json` beside the entry point. Only use trusted weights and serialized artifacts. The vocabulary and model files must come from the same run.
3. Launch `python -m streamlit run app.py`. Optional NLTK data can be installed separately with `python setup_nltk.py`. The statistics view has a fallback when tokenization data is absent.
4. Test Text Analysis with an English paragraph, then try Model Comparison and inspect the historical-results caveat. Each model used should appear in the sidebar.
5. Enable optional explanations only if you have configured a valid `OPENAI_API_KEY` in Streamlit secrets and have permission to share the submitted text. Keep credentials out of Git.

Run these checks in the target environment. Local tests use synthetic inputs and do not verify a hosted deployment or its performance.
