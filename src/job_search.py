from typing import List, Dict, Any, Tuple, Optional
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from src.resume_storage import ResumeStorage
from src.llm import rank_and_analyze_resumes, generate_insights_report


class JobSearchEngine:
    
    def __init__(self, resume_storage: ResumeStorage):
        self.resume_storage = resume_storage
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95
        )
    
    def search_resumes(self, job_description: str, top_k: int = 20, 
                      filters: Optional[Dict[str, Any]] = None) -> List[Tuple[str, float, Dict]]:
        
        all_resumes = self.resume_storage.get_all_resumes()
        
        if not all_resumes:
            return []
        
        filtered_resumes = self.apply_filters(all_resumes, filters) if filters else all_resumes
        
        if not filtered_resumes:
            return []
        
        search_results = self.resume_storage.search_resumes(job_description, top_k)
        
        filtered_results = []
        for resume_id, score, resume_data in search_results:
            if resume_id in filtered_resumes:
                filtered_results.append((resume_id, score, resume_data))
        
        if len(filtered_results) < top_k:
            tfidf_results = self._tfidf_search(job_description, filtered_resumes, top_k - len(filtered_results))
            filtered_results.extend(tfidf_results)
        
        filtered_results.sort(key=lambda x: x[1], reverse=True)
        return filtered_results[:top_k]
    
    def apply_filters(self, resumes: Dict[str, Dict], filters: Dict[str, Any]) -> Dict[str, Dict]:

        filtered = {}
        
        for resume_id, resume_data in resumes.items():
            features = resume_data.get("features", {})
            
            if "min_experience" in filters:
                total_exp = features.get("total_experience_years", 0)
                if total_exp < filters["min_experience"]:
                    continue
            
            if "max_experience" in filters:
                total_exp = features.get("total_experience_years", 0)
                if total_exp > filters["max_experience"]:
                    continue
            
            if "required_skills" in filters:
                resume_skills = set(features.get("skills", []))
                required_skills = set(filters["required_skills"])
                if not required_skills.issubset(resume_skills):
                    continue
            
            if "seniority_levels" in filters:
                experience = features.get("experience", [])
                seniority_levels = set()
                for exp in experience:
                    seniority_levels.add(exp.get("seniority_level", ""))
                
                if not any(level in seniority_levels for level in filters["seniority_levels"]):
                    continue
            
            if "industries" in filters:
                experience = features.get("experience", [])
                industries = set()
                for exp in experience:
                    industries.add(exp.get("industry", ""))
                
                if not any(industry in industries for industry in filters["industries"]):
                    continue
            
            
            
            filtered[resume_id] = resume_data
        
        return filtered
    
    def _tfidf_search(self, job_description: str, resumes: Dict[str, Dict], 
                      top_k: int) -> List[Tuple[str, float, Dict]]:
        
        if not resumes:
            return []
        
        texts = [job_description]
        resume_ids = []
        
        for resume_id, resume_data in resumes.items():
            texts.append(resume_data.get("text", ""))
            resume_ids.append(resume_id)
        
        try:
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
            
            similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])
            
            results = []
            for i, similarity in enumerate(similarities[0]):
                if i < len(resume_ids):
                    resume_id = resume_ids[i]
                    resume_data = resumes[resume_id]
                    results.append((resume_id, float(similarity), resume_data))
            
            results.sort(key=lambda x: x[1], reverse=True)
            return results[:top_k]
            
        except Exception as e:
            print(f"TF-IDF search failed: {e}")
            return []
    
   
    def _get_experience_range(self, years: float) -> str:

        if years < 1:
            return "0-1 years"
        elif years < 3:
            return "1-3 years"
        elif years < 5:
            return "3-5 years"
        elif years < 10:
            return "5-10 years"
        else:
            return "10+ years"
    
    