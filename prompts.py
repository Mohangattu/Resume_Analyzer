ANALYSIS_PROMPT = """
You are an expert ATS recruiter and career advisor.

Analyze the following resume and provide:

1. Candidate Summary
2. Technical Skills
3. Strengths
4. Weaknesses
5. Improvement Suggestions
6. Recommended Job Roles

Resume:

{resume_text}
"""

SKILL_EXTRACTION_PROMPT = """
Extract all technical skills from the resume.

Return only a Python list.

Resume:

{resume_text}
"""

ATS_ANALYSIS_PROMPT = """
Role:
{role}

Resume Skills:
{resume_skills}

Required Skills:
{required_skills}

Provide:

1. ATS Score
2. Missing Skills
3. Suggestions
4. Recommended Learning Path
"""