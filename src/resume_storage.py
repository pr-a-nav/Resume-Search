import os
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import uuid

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.parsing import extract_text_from_file, extract_contacts, extract_experience
from src.skills import extract_skills_from_text


class ResumeStorage:
    
    def __init__(self, storage_dir: str = "data/resumes"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=1.0
        )
        
        self.resumes_file = self.storage_dir / "resumes.json"
        self.tfidf_matrix_file = self.storage_dir / "tfidf_matrix.pkl"
        self.metadata_file = self.storage_dir / "metadata.pkl"
        self.skills_index_file = self.storage_dir / "skills_index.pkl"
        
        self.resumes_data = self.load_resumes()
        self.tfidf_matrix = self.load_tfidf_matrix()
        self.metadata = self.load_metadata()
        self.skills_index = self.load_skills_index()
        
        self.skills_catalog = self.load_skills_catalog()
        
        if self.resumes_data:
            try:
                self.metadata["count"] = len(self.resumes_data)
            except Exception:
                self.metadata = {"count": len(self.resumes_data)}

            self.update_tfidf_matrix()
    
    def load_skills_catalog(self) -> List[str]:
        skills_path = Path("data/skills.csv")
        if skills_path.exists():
            df = pd.read_csv(skills_path)
            return df["skill"].dropna().astype(str).str.strip().unique().tolist()
        return []
    
    def load_resumes(self) -> Dict[str, Dict]:

        if self.resumes_file.exists():
            with open(self.resumes_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def load_tfidf_matrix(self) -> Optional[np.ndarray]:

        if self.tfidf_matrix_file.exists():
            with open(self.tfidf_matrix_file, 'rb') as f:
                return pickle.load(f)
        return None
    
    def load_metadata(self) -> Dict[str, Any]:

        if self.metadata_file.exists():
            with open(self.metadata_file, 'rb') as f:
                return pickle.load(f)
        return {"count": 0}
    
    def load_skills_index(self) -> Dict[str, List[str]]:

        if self.skills_index_file.exists():
            with open(self.skills_index_file, 'rb') as f:
                return pickle.load(f)
        return {}
    
    def save_resumes(self):

        with open(self.resumes_file, 'w', encoding='utf-8') as f:
            json.dump(self.resumes_data, f, indent=2, ensure_ascii=False)
    
    def save_tfidf_matrix(self):

        if self.tfidf_matrix is not None:
            with open(self.tfidf_matrix_file, 'wb') as f:
                pickle.dump(self.tfidf_matrix, f)
    
    def save_metadata(self):

        with open(self.metadata_file, 'wb') as f:
            pickle.dump(self.metadata, f)
    
    def save_skills_index(self):

        with open(self.skills_index_file, 'wb') as f:
            pickle.dump(self.skills_index, f)
    
    def extract_enhanced_features(self, resume_text: str) -> Dict[str, Any]:

        contacts = extract_contacts(resume_text)
        experience = extract_experience(resume_text)
        skills = extract_skills_from_text(resume_text, self.skills_catalog)
        

        enhanced_experience = self.enhance_experience_extraction(resume_text, experience)
        
        skills_categorized = self.categorize_skills(skills)
        
        features = {
            "contacts": contacts,
            "experience": enhanced_experience,
            "skills": list(skills),
            "skills_categorized": skills_categorized,
            "total_experience_years": self.calculate_total_experience(enhanced_experience),
            "education": self.extract_education(resume_text),
            "certifications": self.extract_certifications(resume_text),
            "languages": self.extract_languages(resume_text),
            "text_length": len(resume_text),
            "word_count": len(resume_text.split()),
            "extraction_timestamp": datetime.now().isoformat()
        }
        
        return features
    
    def enhance_experience_extraction(self, text: str, basic_experience: List[Dict]) -> List[Dict]:

        enhanced = []
        
        for exp in basic_experience:
            enhanced_exp = exp.copy()
            
            enhanced_exp["duration_months"] = self.extract_duration_months(exp.get("dates", ""))
            
            enhanced_exp["seniority_level"] = self.extract_seniority_level(exp.get("title", ""))
            
            enhanced_exp["industry"] = self.extract_industry(exp.get("company", ""))
            
            enhanced_exp["achievements"] = self.extract_achievements(exp.get("bullets", ""))
            
            enhanced.append(enhanced_exp)
        
        return enhanced
    
    def extract_duration_months(self, date_text: str) -> int:
        import re
        
        month_pattern = r'(\d+)\s*(?:months?|mo)'
        year_pattern = r'(\d+(?:\.\d+)?)\s*(?:years?|yr)'
        
        months = re.findall(month_pattern, date_text.lower())
        years = re.findall(year_pattern, date_text.lower())
        
        total_months = 0
        for month in months:
            total_months += int(month)
        for year in years:
            total_months += int(float(year) * 12)
        
        return total_months
    
    def extract_seniority_level(self, title: str) -> str:
        title_lower = title.lower()
        
        if any(word in title_lower for word in ["senior", "sr", "lead", "principal", "staff"]):
            return "Senior"
        elif any(word in title_lower for word in ["junior", "jr", "entry", "associate"]):
            return "Junior"
        elif any(word in title_lower for word in ["manager", "director", "head", "vp", "vice president"]):
            return "Management"
        elif any(word in title_lower for word in ["intern", "internship"]):
            return "Intern"
        else:
            return "Mid-level"
    
    def extract_industry(self, company: str) -> str:
        company_lower = company.lower()
        
        industry_keywords = {
            "Technology": ["tech", "software", "ai", "ml", "data", "cloud", "cyber"],
            "Finance": ["bank", "financial", "investment", "credit", "fintech"],
            "Healthcare": ["health", "medical", "pharma", "biotech", "hospital"],
            "Education": ["university", "college", "school", "education", "academy"],
            "Retail": ["retail", "commerce", "ecommerce", "shopping", "store"],
            "Manufacturing": ["manufacturing", "industrial", "production", "factory"]
        }
        
        for industry, keywords in industry_keywords.items():
            if any(keyword in company_lower for keyword in keywords):
                return industry
        
        return "Other"
    
    def extract_achievements(self, bullets: str) -> List[str]:
        if not bullets:
            return []
        
        achievement_indicators = [
            "increased", "improved", "reduced", "achieved", "delivered", 
            "implemented", "developed", "created", "built", "launched",
            "optimized", "streamlined", "enhanced", "boosted", "accelerated"
        ]
        
        bullet_lines = bullets.split('\n')
        achievements = []
        
        for bullet in bullet_lines:
            bullet_lower = bullet.lower()
            if any(indicator in bullet_lower for indicator in achievement_indicators):
                achievements.append(bullet.strip())
        
        return achievements[:3]  
    
    def categorize_skills(self, skills: set) -> Dict[str, List[str]]:
        skill_categories = {
            "Programming Languages": [],
            "Frameworks": [],
            "Databases": [],
            "Cloud Platforms": [],
            "Tools": [],
            "Soft Skills": [],
            "Other": []
        }
        
        programming_languages = ["python", "java", "javascript", "typescript", "c++", "c#", "go", "rust", "php", "ruby", "swift", "kotlin"]
        frameworks = ["react", "angular", "vue", "django", "flask", "spring", "express", "fastapi", "tensorflow", "pytorch", "scikit-learn"]
        databases = ["mysql", "postgresql", "mongodb", "redis", "elasticsearch", "sqlite", "oracle", "sql server"]
        cloud_platforms = ["aws", "azure", "gcp", "google cloud", "amazon web services", "microsoft azure"]
        tools = ["docker", "kubernetes", "git", "jenkins", "ci/cd", "terraform", "ansible", "linux", "bash"]
        
        for skill in skills:
            skill_lower = skill.lower()
            
            if any(lang in skill_lower for lang in programming_languages):
                skill_categories["Programming Languages"].append(skill)
            elif any(fw in skill_lower for fw in frameworks):
                skill_categories["Frameworks"].append(skill)
            elif any(db in skill_lower for db in databases):
                skill_categories["Databases"].append(skill)
            elif any(cloud in skill_lower for cloud in cloud_platforms):
                skill_categories["Cloud Platforms"].append(skill)
            elif any(tool in skill_lower for tool in tools):
                skill_categories["Tools"].append(skill)
            else:
                skill_categories["Other"].append(skill)
        
        return skill_categories
    
    def calculate_total_experience(self, experience: List[Dict]) -> float:
        total_months = sum(exp.get("duration_months", 0) for exp in experience)
        return round(total_months / 12, 1)
    
    def extract_education(self, text: str) -> List[Dict]:
        import re
        
        education_patterns = [
            r"(bachelor|b\.?s\.?|b\.?a\.?|master|m\.?s\.?|m\.?a\.?|phd|doctorate|mba)",
            r"(university|college|institute|school)"
        ]
        
        education = []
        lines = text.split('\n')
        
        for line in lines:
            line_lower = line.lower()
            if any(pattern in line_lower for pattern in ["bachelor", "master", "phd", "degree", "university", "college"]):
                education.append({"institution": line.strip(), "degree": ""})
        
        return education[:3]  
    
    def extract_certifications(self, text: str) -> List[str]:
        cert_keywords = ["certified", "certification", "certificate", "license", "credential"]
        certifications = []
        
        lines = text.split('\n')
        for line in lines:
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in cert_keywords):
                certifications.append(line.strip())
        
        return certifications[:5]  
    
    def extract_languages(self, text: str) -> List[str]:
        common_languages = ["english", "spanish", "french", "german", "chinese", "japanese", "korean", "arabic", "hindi", "portuguese"]
        languages = []
        
        text_lower = text.lower()
        for lang in common_languages:
            if lang in text_lower:
                languages.append(lang.title())
        
        return languages
    
    def add_resume(self, uploaded_file, filename: str = None) -> str:

        resume_id = str(uuid.uuid4())
        
        resume_text = extract_text_from_file(uploaded_file)
        features = self.extract_enhanced_features(resume_text)
        

        resume_data = {
            "id": resume_id,
            "filename": filename or uploaded_file.name,
            "text": resume_text,
            "features": features,
            "upload_timestamp": datetime.now().isoformat(),
            "file_size": len(uploaded_file.read()),
            "file_type": uploaded_file.name.split('.')[-1].lower()
        }
        
        self.resumes_data[resume_id] = resume_data
        
        self.update_tfidf_matrix()
        
        self.metadata["count"] += 1
        

        for skill in features["skills"]:
            if skill not in self.skills_index:
                self.skills_index[skill] = []
            self.skills_index[skill].append(resume_id)
        
        self.save_resumes()
        self.save_tfidf_matrix()
        self.save_metadata()
        self.save_skills_index()
        
        return resume_id
    
    def update_tfidf_matrix(self):

        if not self.resumes_data:
            self.tfidf_matrix = None
            return
        
        texts = [resume["text"] for resume in self.resumes_data.values()]
        
        num_docs = len(texts)
        if num_docs == 1:
            vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=1,
                max_df=1.0
            )
        else:
            vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.95
            )
        
        self.tfidf_matrix = vectorizer.fit_transform(texts)
        self.tfidf_vectorizer = vectorizer
    
    def search_resumes(self, job_description: str, top_k: int = 10) -> List[Tuple[str, float, Dict]]:

        if self.tfidf_matrix is None or self.metadata["count"] == 0:
            return []
        
        jd_vector = self.tfidf_vectorizer.transform([job_description])
        
        similarities = cosine_similarity(jd_vector, self.tfidf_matrix).flatten()
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        resume_ids = list(self.resumes_data.keys())
        
        for idx in top_indices:
            if idx < len(resume_ids):
                resume_id = resume_ids[idx]
                resume_data = self.resumes_data[resume_id]
                score = float(similarities[idx])
                results.append((resume_id, score, resume_data))
        
        return results
    
    def get_resume(self, resume_id: str) -> Optional[Dict]:
        return self.resumes_data.get(resume_id)
    
    def get_all_resumes(self) -> Dict[str, Dict]:
        return self.resumes_data
    
    def delete_resume(self, resume_id: str) -> bool:
        if resume_id not in self.resumes_data:
            return False
        
        del self.resumes_data[resume_id]
        
        for skill, resume_ids in self.skills_index.items():
            if resume_id in resume_ids:
                resume_ids.remove(resume_id)
        
        self.metadata["count"] -= 1
        
        self.update_tfidf_matrix()
        
        self.save_resumes()
        self.save_tfidf_matrix()
        self.save_metadata()
        self.save_skills_index()
        
        return True
    
    