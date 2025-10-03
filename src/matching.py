from typing import Iterable, Tuple, Set, List

import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai

CLIENT_CONFIGURED = False
EMBED_MODEL = "text-embedding-004"


def configure_client() -> None:
	global CLIENT_CONFIGURED
	if CLIENT_CONFIGURED:
		return
		# using API Key blatantly for testing here after uploading to github .env file will not be there
	api_key = os.getenv("GEMINI_API_KEY") or "AIzaSyBV9AlAnqdmvsA7v_CMKnI7xv1A5p9iguQ"
	genai.configure(api_key=api_key)
	CLIENT_CONFIGURED = True


def embed(texts: List[str]) -> np.ndarray:
	configure_client()
	
	embeddings: List[List[float]] = []
	for t in texts:
		resp = genai.embed_content(model=EMBED_MODEL, content=t or "")
		vec = resp.get("embedding") or resp.get("data", [{}])[0].get("embedding", {}).get("values")
		if isinstance(vec, dict) and "values" in vec:
			vec = vec["values"]
		embeddings.append(vec or [])
	
	return embeddings


def compute_match_score(resume_text: str, jd_text: str,
					  resume_skills: Iterable[str], jd_skills: Iterable[str]) -> Tuple[float, Set[str], Set[str]]:
	emb = embed([resume_text or "", jd_text or ""])
	text_sim = float(cosine_similarity(emb[0:1], emb[1:2])[0, 0])

	resume_set = set(map(str.strip, resume_skills))
	jd_set = set(map(str.strip, jd_skills))
	overlap = resume_set & jd_set
	missing = jd_set - resume_set

	coverage = (len(overlap) / max(len(jd_set), 1))
	score = 0.6 * text_sim + 0.4 * coverage
	print(f"Score: {score}, Overlap: {overlap}, Missing: {missing}")
	return score, overlap, missing



