from pathlib import Path

import streamlit as st
import pandas as pd

from src.skills import load_skills, extract_skills_from_text
from src.matching import compute_match_score
from src.llm import assess_fit
from src.resume_storage import ResumeStorage
from src.job_search import JobSearchEngine

st.set_page_config(page_title="Resume Uploader & JD Search", layout="wide")

@st.cache_resource
def get_resume_storage():

    return ResumeStorage()

@st.cache_resource
def get_job_search_engine():

    storage = get_resume_storage()
    return JobSearchEngine(storage)

@st.cache_data(show_spinner=False)
def get_skills_df() -> pd.DataFrame:
	data_path = Path("data/skills.csv")
	if not data_path.exists():
		data_path.parent.mkdir(parents=True, exist_ok=True)
		data_path.write_text("skill\nPython\nSQL\nTensorFlow\nPyTorch\nPandas\nNumPy\nScikit-learn\nNLP\nComputer Vision\nDocker\nKubernetes\nAWS\nGCP\nAzure\nSpark\nHadoop\nTableau\nPower BI\nExcel\nGit\nLinux\nREST APIs\nGraphQL\nJava\nC++\nJavaScript\nTypeScript\nGo\nBash\nAirflow\nDBT\nSnowflake\nRedshift\nPostgreSQL\nMySQL\nNoSQL\nMongoDB\nRedis\nKafka\nElasticsearch\nFastAPI\nFlask\nDjango\nStreamlit\nMatplotlib\nSeaborn\nPlotly\nXGBoost\nLightGBM\nCatBoost\nSageMaker\n")
	return pd.read_csv(data_path)

resume_storage = get_resume_storage()
skills_df = get_skills_df()
all_skills = skills_df["skill"].dropna().astype(str).str.strip().unique().tolist()

st.title(" Resume Uploader & JD Search")
st.caption("Upload resumes, then search and rank by Job Description with Gemini")


st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choose a page", [
    "📄 Upload Resumes", 
    "🔍 Search by Job Description",
])

if page == "📄 Upload Resumes":
    st.header("Upload Resumes")
    st.subheader("Upload Resumes (PDF/DOCX/TXT)")
    resume_files = st.file_uploader("Choose files", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if resume_files:
        with st.spinner("Processing resumes..."):
            added = []
            for rf in resume_files:
                rid = resume_storage.add_resume(rf, rf.name)
                added.append((rid, rf.name))
        st.success(f" Stored {len(added)} resume(s)")
        for rid, name in added:
            with st.expander(f"📋 Extracted Info — {name} ({rid[:8]}…)"):
                rd = resume_storage.get_resume(rid)
                st.json(rd.get("features", {}))

elif page == "🔍 Search by Job Description":
    st.header("Search by Job Description")
    
    jd_text = st.text_area("Job Description", height=200, placeholder="Enter job description to search for matching resumes")
    
    top_k = st.slider("Number of results", 5, 10, 15)
    top_n = st.slider("AI-assess top N", 2, 5, 10)
    
    filters = {}
    
    if st.button(" Search", type="primary"):
        if not jd_text.strip():
            st.error("Please enter a job description.")
            st.stop()
        
        with st.spinner(" Searching resumes..."):
            search_results = resume_storage.search_resumes(jd_text, top_k)
        
        if not search_results:
            st.warning("No resumes found matching your criteria.")
            st.stop()

        st.success(f"Found {len(search_results)} matching resumes!")
        
        st.subheader("📋 Search Results")
        
        for i, (resume_id, score, resume_data) in enumerate(search_results):
            features = resume_data.get("features", {})
            contacts = features.get("contacts", {})
            
            with st.expander(f"#{i+1} - Score: {score:.3f} - {contacts.get('email', 'Unknown')}"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Total Experience:** {features.get('total_experience_years', 0)} years")
                    st.write(f"**Skills:** {', '.join(features.get('skills', [])[:10])}")
                
                with col2:
                    experience = features.get("experience", [])
                    if experience:
                        st.write("**Recent Roles:**")
                        for exp in experience[:2]:
                            st.write(f"• {exp.get('title', 'N/A')} at {exp.get('company', 'N/A')}")
                
                if st.button(f"View Full Profile", key=f"view_{resume_id}"):
                    st.json(features)
        
        st.subheader(" AI Assessment for Top Candidates")
        jd_skills = extract_skills_from_text(jd_text, all_skills)
        for rank, (res_id, score, res_data) in enumerate(search_results[:top_n], start=1):
            feats = res_data.get("features", {})
            res_text = res_data.get("text", "")
            res_skills = set(feats.get("skills", []))
            score_embed, ov, miss = compute_match_score(res_text, jd_text, res_skills, jd_skills)
            with st.expander(f"#{rank} — Score: {score_embed:.3f}"):
                st.write("**Summary**")
                with st.spinner("🤖 AI assessment..."):
                    a = assess_fit(res_text, jd_text, sorted(list(ov)), sorted(list(miss)))
                st.write(a.get("summary", ""))
                st.write("Overlapping skills:", sorted(list(ov)))
                st.write("Missing skills:", sorted(list(miss)))


st.divider()
st.caption(" Resume Matching System for Recruiters")
