# University Society Event Assistant

A single-agent university event assistant with four custom CrewAI tools and a Streamlit interface. Groq provides the LLM API. The agent can answer event FAQs, check available seats, register attendees after human approval, and draft (not send) reminder messages.

## Features

- Event FAQ search from `event_info.txt`
- Seat availability check using `attendees.csv`
- Attendee registration with a human approval checkbox
- Reminder drafting (messages are not sent)
- Custom Python Think → Act → Observe loop
- Maximum of six tool-call steps
- Execution logs displayed in Streamlit

## Project files

- `app.py` — Streamlit application and agent loop
- `event_info.txt` — sample event details
- `attendees.csv` — sample registrations
- `requirements.txt` — dependencies
- `.env.example` — environment variable template
- `.gitignore` — prevents secrets and local files from being committed

## Run locally

1. Install Python 3.10–3.12 (recommended).
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add your Groq API key:

   ```env
   GROQ_API_KEY=your_groq_api_key
   GROQ_MODEL=openai/gpt-oss-120b
   ```

5. Start Streamlit:

   ```bash
   streamlit run app.py
   ```

## Run on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app and select `app.py` as the main file.
3. Open the app's **Settings → Secrets** and add:

   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```

4. Deploy the app. Do not commit `.env` or your API key to GitHub.

## Google Colab

The project can also be run from the provided notebook. For Colab Secrets, store your key as `APIQ` and load it with:

```python
from google.colab import userdata
GROQ_API_KEY = userdata.get("APIQ")
```

For the CrewAI LiteLLM integration, install the optional provider dependencies with:

```python
%pip install -q -U "crewai[litellm]" litellm groq
```

Restart the runtime after installation, then verify imports before running the notebook.

## Human approval and limitations

The app requires the approval checkbox before the registration tool can write to `attendees.csv`. Reminder messages are generated as drafts only and are never sent. The sample data is illustrative. For a public multi-user deployment, use a database with authentication and transaction-safe registration rather than a shared CSV file.
