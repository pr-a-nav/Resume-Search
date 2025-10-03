# Resume + JD Matcher (Streamlit)

This is a small app to upload resumes and match them to a job description. It shows top matches and a short AI note for the best ones.

## What you need


## Setup
1) Create a virtual env and install deps:
```bash
python -m venv .venv
.venv\Scripts\activate  
pip install -r requirements.txt
```

2) Add your API key:
- Create a file named `.env` in the project folder
- Put this line inside (replace with your real key):
```
GEMINI_API_KEY=YOUR_KEY_HERE
```

## Run
```bash
streamlit run app.py
```

## How to use
1) Open the app in your browser (Streamlit will show the URL)
2) Upload one or more resumes you can upload resumes from sample resumes folder (PDF, DOCX, or TXT)
3) Go to “Search by Job Description”
4) Paste the JD text and click Search
5) See ranked results and a quick AI assessment for the top ones

## Tips
- To reset everything, you can delete files in `data/resumes/` (they will be recreated after you upload resumes again)
- Keep `data/skills.csv` (it’s the base list used for skill matching)








