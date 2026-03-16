# Resume Builder

Resume Builder is a Django 5 application for maintaining a master career vault and generating tailored resumes against a job description using LangGraph and Groq.

## User Flows

### Non-Technical Users

- Save a profile with contact information and social links.
- Add experience, projects, and skills manually from the dashboard.
- Generate a tailored resume from the saved vault.

### Technical Users

- Do everything above.
- Optionally use `GitHub Import` to sync non-forked public repositories into the master vault.

## Stack

- Backend: Django 5.x on Python 3.11
- AI orchestration: LangGraph
- LLM: Groq with `llama-3.1-8b-instant` by default
- Retrieval: local BM25 ranking over saved vault content
- GitHub sync: PyGithub
- PDF generation: WeasyPrint

## Setup

```bash
chmod +x setup_env.sh
./setup_env.sh
source venv/bin/activate
python manage.py migrate
```

## Groq Setup

Set your Groq API key before running resume generation or GitHub import:

```bash
export GROQ_API_KEY=your_groq_api_key
export GROQ_MODEL=llama-3.1-8b-instant
```

You can also place the same values in a local `.env` file.

## Optional GitHub Access

Unauthenticated GitHub API access has low rate limits. For better reliability:

```bash
export GITHUB_TOKEN=your_token_here
```

## Run the App

```bash
python manage.py runserver
```

Open `http://127.0.0.1:8000/`.

## How Resume Generation Works

1. Save your profile, experiences, projects, and skills in the dashboard.
2. Paste a job description into `Tailor My Resume`.
3. LangGraph executes four nodes:
   - `Analyze`: extracts selection criteria and keywords from the job description.
   - `Filter`: searches the vault for relevant experience and projects.
   - `Tailor`: rewrites selected content into STAR-style resume bullets.
   - `Review`: removes placeholder text and cleans the final JSON.
4. The tailored resume is rendered in the web UI and can be exported to PDF.

## GitHub Import

The GitHub importer:

- Fetches all public repositories for a username.
- Skips forked repositories.
- Uses Groq to summarize each repository name and README into a professional 3-sentence vault summary.
- Saves imported repositories into `MasterProject` so they are available for resume tailoring.

## Notes

- Generated resumes are stored in the database as structured JSON.
- If no relevant projects are found for a job description, the agent prioritizes experience content.
