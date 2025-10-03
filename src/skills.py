from typing import Iterable, List, Set

import re
import pandas as pd
from rapidfuzz import fuzz, process


def load_skills(skills_csv_path: str) -> List[str]:
	return (
		pd.read_csv(skills_csv_path)["skill"]
		.dropna()
		.astype(str)
		.str.strip()
		.unique()
		.tolist()
	)


def normalize_token(token: str) -> str:
	return token.lower().strip()


def extract_skills_from_text(text: str, skill_catalog: Iterable[str],
							  threshold: int = 90) -> Set[str]:
	if not text:
		return set()

	candidates = list({normalize_token(t) for t in text.replace("\n", " ").split()})
	matches: Set[str] = set()
	for skill in skill_catalog:
		query = normalize_token(skill)
		best = process.extractOne(query, candidates, scorer=fuzz.token_set_ratio)
		if best and best[1] >= threshold:
			matches.add(skill)


	return matches 





