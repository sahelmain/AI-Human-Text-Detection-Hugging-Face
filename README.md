---
title: AI vs Human Text Detection
emoji: 🤖
colorFrom: blue
colorTo: red
sdk: streamlit
sdk_version: 1.28.1
app_file: app.py
pinned: false
license: mit
---

# Human and AI essay classification for Streamlit

[Main project and evaluation](https://github.com/sahelmain/AI-Human-Text-Detection-Deep-Learning)

This deployment variant uses the shared [inference code](text_pipeline.py) for all six classifiers. Use the main project for the training notebook, split design and results. The [legacy results](historical_results.json) reflect one historical notebook run. The bundled model files have no verified accuracy on unseen prompts. Predictions can be wrong and cannot establish authorship.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python -m streamlit run app.py
```

## In-process prediction interface

[APIEndpoints](api_endpoints.py) is a Python adapter. It does not start an HTTP service. Pass the same initialized bundle used by Streamlit, along with your validation and analytics dependencies.

```python
from api_endpoints import APIEndpoints, PredictionRequest

api = APIEndpoints(model_loader, security_manager, analytics_manager, models=models)
result = api.predict_text(PredictionRequest("An example passage.", "CNN"), user_id)
```

A missing classifier or preprocessing asset returns code 503 without a prediction. The tests exercise this case and compare repeat predictions from an injected model. The [launch checklist](DEPLOYMENT.md) covers trusted files, optional NLTK data and the API key for explanations.
