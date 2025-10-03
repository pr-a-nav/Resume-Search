import re
from io import BytesIO
from typing import Dict, List

import fitz  # PyMuPDF
from docx import Document

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:(?:\+\d{1,3}[\s-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s-]?)?\d{3,4}[\s-]?\d{4}")
DATE_RE = re.compile(r"(?i)\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|January|February|March|April|June|July|August|September|October|November|December)\s+\d{4}\b|\b\d{2}/\d{4}\b|\b\d{4}\b")
TITLE_HINTS = [
	"engineer", "developer", "scientist", "manager", "lead", "analyst", "specialist",
	"consultant", "architect", "intern", "director", "head", "principal"
]
COMPANY_HINTS = ["inc", "llc", "ltd", "technologies", "labs", "solutions", "systems", "corp", "company"]


def _extract_text_pdf(file_bytes: bytes) -> str:
	text_parts = []
	with fitz.open(stream=file_bytes, filetype="pdf") as doc:
		for page in doc:
			text_parts.append(page.get_text())
	return "\n".join(text_parts)


def _extract_text_docx(file_bytes: bytes) -> str:
	bio = BytesIO(file_bytes)
	doc = Document(bio)
	return "\n".join(para.text for para in doc.paragraphs)


def extract_text_from_file(uploaded_file) -> str:
	data = uploaded_file.read()
	name = uploaded_file.name.lower()
	if name.endswith(".pdf"):
		return _extract_text_pdf(data)
	elif name.endswith(".docx"):
		return _extract_text_docx(data)
	elif name.endswith(".txt"):
		# Decode plain text files
		try:
			return data.decode("utf-8")
		except Exception:
			return data.decode("utf-8", errors="ignore")
	else:
		raise ValueError("Unsupported file type. Please upload PDF or DOCX.")


def extract_contacts(text: str) -> Dict[str, str]:
	emails = EMAIL_RE.findall(text or "")
	phones = PHONE_RE.findall(text or "")
	return {
		"email": emails[0] if emails else "",
		"phone": phones[0] if phones else "",
	}


def extract_experience(text: str) -> List[Dict[str, str]]:
	
	if not text:
		return []
	lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
	entries: List[TDict[str, str]] = []
	current: TDict[str, str] = {}
	bullets: List[str] = []

	def flush():
		nonlocal current, bullets
		if current:
			current["bullets"] = "\n".join(bullets).strip()
			entries.append(current.copy())
		current = {}
		bullets = []

	for line in lines:
		low = line.lower()
		
		if DATE_RE.search(line) and any(h in low for h in TITLE_HINTS + COMPANY_HINTS):
			flush()
			current = {
				"header": line,
				"title": "",
				"company": "",
				"dates": "",
			}
			current["dates"] = ", ".join(DATE_RE.findall(line))
			if " - " in line:
				parts = line.split(" - ", 1)
				current["title"] = parts[0].strip()
				current["company"] = parts[1].strip()
			else:
				current["title"] = line
				current["company"] = ""
		elif line.startswith("•") or line.startswith("-"):
			bullets.append(line.lstrip("•- "))
		else:
			if current:
				if not current.get("company") and any(h in low for h in COMPANY_HINTS):
					current["company"] = line
				elif not current.get("title") and any(h in low for h in TITLE_HINTS):
					current["title"] = line
				else:
					bullets.append(line)

	flush()
	return entries[:5]
