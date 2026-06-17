from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import ast
import json
load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)




def extract_resume_skills(resume_text):

    prompt = PromptTemplate(
        template="""
Extract all technical skills from the resume.

Return ONLY a Python list with no markdown, no code blocks, no extra text.

Example:

["Python", "SQL", "Docker"]

Resume:
{resume_text}
""",
        input_variables=["resume_text"]
    )

    chain = prompt | llm

    response = chain.invoke({
        "resume_text": resume_text
    })

    # strip markdown code fences if LLM wraps the list
    content = response.content.strip()
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("python"):
            content = content[6:]
        content = content.strip()

    try:
        return ast.literal_eval(content)
    except Exception:
        return []

def generate_role_skills(role):

    prompt = PromptTemplate(
        template="""
You are an expert technical recruiter.

For the role:

{role}

Generate the top technical skills required.

Return ONLY valid JSON with no markdown, no code blocks, no extra text.

Example:

{{
    "skills": [
        "Python",
        "SQL",
        "Docker"
    ]
}}
""",
        input_variables=["role"]
    )

    chain = prompt | llm

    response = chain.invoke({
        "role": role
    })

    # strip markdown code fences if LLM wraps the JSON
    content = response.content.strip()
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    try:
        data = json.loads(content)
        return data["skills"]
    except Exception:
        return []



def calculate_ats(resume_skills, required_skills):

    resume_lower = [skill.lower() for skill in resume_skills]

    matched = [
        skill
        for skill in required_skills
        if skill.lower() in resume_lower
    ]

    missing = [
        skill
        for skill in required_skills
        if skill not in matched
    ]

    score = round(
        len(matched) / len(required_skills) * 100,
        2
    ) if required_skills else 0

    return {
        "score": score,
        "matched": matched,
        "missing": missing
    }


def generate_suggestions(role, missing_skills):

    prompt = PromptTemplate(
        template="""
Role:
{role}

Missing Skills:
{missing_skills}

Give:

1. Learning Roadmap
2. Projects to Build
3. Resume Suggestions
""",
        input_variables=["role", "missing_skills"]
    )

    chain = prompt | llm

    response = chain.invoke({
        "role": role,
        "missing_skills": ", ".join(missing_skills)
    })

    return response.content