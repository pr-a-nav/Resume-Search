import os
from typing import List, Dict, Any, Tuple
import json
from dotenv import load_dotenv

import google.generativeai as genai

load_dotenv()

_MODEL = "gemini-2.0-flash"


_MODEL_CANDIDATES = [
	"gemini-2.0-flash",
	"gemini-2.0-pro",
	"gemini-2.0-pro-exp",
	"gemini-1.5-flash",
	"gemini-1.5-flash-8b",
	"gemini-1.5-pro",
	"gemini-1.0-pro"
]
CONFIGURED = False
model_instance = None



def configure():
	global CONFIGURED, model_instance
	if CONFIGURED:
		return
	api_key = os.getenv("GEMINI_API_KEY") or "AIzaSyBV9AlAnqdmvsA7v_CMKnI7xv1A5p9iguQ"
	genai.configure(api_key=api_key)
	# Initialize with the first candidate; run() will handle fallbacks on 404
	try:
		model_instance = genai.GenerativeModel(_MODEL)
	except Exception:
		# Defer full fallback to run() to avoid raising during app boot
		model_instance = genai.GenerativeModel(_MODEL_CANDIDATES[0])
	CONFIGURED = True








def run(prompt: str) -> str:
	configure()

	last_error = None
	for idx, model_name in enumerate([getattr(model_instance, "model", _MODEL)] + _MODEL_CANDIDATES):
		try:
			if idx > 0:
				candidate = model_name
				try:
					candidate_instance = genai.GenerativeModel(candidate)
				except Exception as e_init:
					last_error = e_init
					continue
				globals()["_model_instance"] = candidate_instance
			response = model_instance.generate_content(prompt)
			return response.text if getattr(response, "text", None) else "No response generated"
		except Exception as e:
			msg = str(e).lower()
			last_error = e
			if "404" in msg or "not found" in msg or "unsupported" in msg or "ListModels" in msg:
				continue
			break
	return f"Error generating response: {str(last_error)}"


def assess_fit(resume_text: str, jd_text: str, overlap_skills: List[str], missing_skills: List[str]) -> Dict[str, str]:
	prompt = (
		"You are an expert technical recruiter.\n"
		"Given a candidate resume and a job description, do the following:\n"
		"1) Provide a brief fit summary (<= 5 sentences).\n"
		"2) Tell if this profile is fit for the resume or not.\n"
		"3) Keep tone neutral and specific.\n\n"
		f"Resume:\n{resume_text}\n\n"
		f"Job Description:\n{jd_text}\n\n"
		f"Overlapping skills: {', '.join(overlap_skills) or 'None'}\n"
		f"Missing skills: {', '.join(missing_skills) or 'None'}\n"
	)
	
	try:
		text = run(prompt)
		return {"summary": text}
	except Exception as e:
		one_liner = (
			f"Overlap: {', '.join(overlap_skills) or 'None'}; "
			f"Missing: {', '.join(missing_skills) or 'None'}."
		)
		return {"summary": f"LLM error: {str(e)}. {one_liner}"}


def rank_and_analyze_resumes(job_description: str, top_resumes: List[Tuple[str, float, Dict]], 
                           max_resumes: int = 5) -> Dict[str, Any]:

	if not top_resumes:
		return {"error": "No resumes provided for ranking"}
	

	resumes_to_analyze = top_resumes[:max_resumes]
	

	resume_summaries = []
	for i, (resume_id, score, resume_data) in enumerate(resumes_to_analyze):
		features = resume_data.get("features", {})
		experience = features.get("experience", [])
		skills = features.get("skills", [])
		contacts = features.get("contacts", {})
		
		summary = f"""
		Candidate {i+1} (Score: {score:.3f}):
		Name: {contacts.get('email', 'N/A').split('@')[0] if contacts.get('email') else 'N/A'}
		Total Experience: {features.get('total_experience_years', 0)} years
		Key Skills: {', '.join(skills[:10])}
		Recent Roles: {', '.join([exp.get('title', 'N/A') for exp in experience[:3]])}
		"""
		resume_summaries.append(summary)
	
	prompt = f"""
	You are an expert technical recruiter and hiring manager. Analyze and rank these candidates for the given job description.
	
	Job Description:
	{job_description}
	
	Candidates:
	{chr(10).join(resume_summaries)}
	
	Please provide:
	1. Overall ranking (1-{len(resumes_to_analyze)}) with brief reasoning
	2. Detailed analysis for each candidate including:
   - Strengths and key qualifications
   - Potential concerns or gaps
   - Cultural fit assessment
   - Interview recommendations
3. Comparative analysis highlighting:
   - Best overall fit
   - Most experienced candidate
   - Best technical skills match
   - Most promising junior candidate (if applicable)
4. Hiring recommendations with specific next steps

Format your response as structured JSON with the following structure:
{{
  "overall_ranking": [
    {{"rank": 1, "candidate_id": "candidate_1", "reasoning": "brief reason"}},
    ...
  ],
  "detailed_analysis": {{
    "candidate_1": {{
      "strengths": ["strength1", "strength2"],
      "concerns": ["concern1", "concern2"],
      "cultural_fit": "assessment",
      "interview_focus": ["area1", "area2"]
    }},
    ...
  }},
  "comparative_analysis": {{
    "best_overall_fit": "candidate_id",
    "most_experienced": "candidate_id",
    "best_technical_match": "candidate_id",
    "most_promising_junior": "candidate_id or null"
  }},
  "hiring_recommendations": {{
    "top_choice": "candidate_id",
    "backup_choice": "candidate_id",
    "next_steps": ["step1", "step2", "step3"]
  }}
}}
	"""
	
	try:
		text = run(prompt)
		

		try:

			start_idx = text.find('{')
			end_idx = text.rfind('}') + 1
			if start_idx != -1 and end_idx != 0:
				json_text = text[start_idx:end_idx]
				analysis = json.loads(json_text)
			else:
				raise ValueError("No JSON found in response")
		except (json.JSONDecodeError, ValueError) as e:
			analysis = {
				"raw_response": text,
				"error": f"Could not parse JSON response: {str(e)}"
			}
		
		return analysis
		
	except Exception as e:
		return {"error": f"LLM analysis failed: {str(e)}"}


def generate_insights_report(job_description: str, search_results: List[Tuple[str, float, Dict]], 
                           analysis: Dict[str, Any]) -> Dict[str, Any]:

	if not search_results:
		return {"error": "No search results to analyze"}
	
	total_candidates = len(search_results)
	avg_score = sum(score for _, score, _ in search_results) / total_candidates
	max_score = max(score for _, score, _ in search_results)
	min_score = min(score for _, score, _ in search_results)
	
	all_skills = []
	experience_years = []
	for _, _, resume_data in search_results:
		features = resume_data.get("features", {})
		all_skills.extend(features.get("skills", []))
		experience_years.append(features.get("total_experience_years", 0))
	
	skill_counts = {}
	for skill in all_skills:
		skill_counts[skill] = skill_counts.get(skill, 0) + 1
	
	top_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)[:10]
	
	avg_experience = sum(experience_years) / len(experience_years) if experience_years else 0
	min_experience = min(experience_years) if experience_years else 0
	max_experience = max(experience_years) if experience_years else 0
	
	insights_prompt = f"""
	Based on the job search results, provide market insights for this role:
	
	Job Description: {job_description}
	
	Search Results Summary:
	- Total candidates found: {total_candidates}
	- Average match score: {avg_score:.3f}
	- Score range: {min_score:.3f} - {max_score:.3f}
	- Experience range: {min_experience} - {max_experience} years (avg: {avg_experience:.1f})
	- Top skills in candidate pool: {', '.join([skill for skill, count in top_skills[:5]])}
	
	Provide insights on:
	1. Market competitiveness for this role
	2. Common skill gaps in the candidate pool
	3. Salary expectations based on experience levels
	4. Hiring timeline recommendations
	5. Alternative sourcing strategies
	"""
	
	try:
		market_insights = run(insights_prompt)
	except Exception as e:
		market_insights = f"Market insights generation failed: {str(e)}"
	
	report = {
		"search_metrics": {
			"total_candidates": total_candidates,
			"average_score": round(avg_score, 3),
			"score_range": {
				"min": round(min_score, 3),
				"max": round(max_score, 3)
			},
			"experience_range": {
				"min": min_experience,
				"max": max_experience,
				"average": round(avg_experience, 1)
			}
		},
		"skill_analysis": {
			"top_skills": top_skills,
			"total_unique_skills": len(skill_counts),
			"skill_distribution": skill_counts
		},
		"candidate_analysis": analysis,
		"market_insights": market_insights,
		"recommendations": {
			"hiring_timeline": "Based on candidate quality and market insights",
			"interview_focus": "Technical skills, experience relevance, and cultural fit",
			"next_steps": [
				"Review top candidates' detailed profiles",
				"Schedule technical interviews",
				"Prepare role-specific questions",
				"Consider skill development programs for promising candidates"
			]
		}
	}
	
	return report
