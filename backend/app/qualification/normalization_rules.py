
import re


DEGREE_PATTERNS = [
    (
        r"^(?:B\.?\s*E\.?|BACHELOR\s+OF\s+ENGINEERING)(?=\s|$|[-,:])",
        "Bachelor of Engineering",
        "bachelor",
    ),
    (
        r"^(?:B\.?\s*TECH\.?|BACHELOR\s+OF\s+TECHNOLOGY)(?=\s|$|[-,:])",
        "Bachelor of Technology",
        "bachelor",
    ),
    (
        r"^(?:B\.?\s*SC\.?|BACHELOR\s+OF\s+SCIENCE)(?=\s|$|[-,:])",
        "Bachelor of Science",
        "bachelor",
    ),
    (
        r"^(?:BCA|BACHELOR\s+OF\s+COMPUTER\s+APPLICATIONS?)(?=\s|$|[-,:])",
        "Bachelor of Computer Applications",
        "bachelor",
    ),
    (
        r"^(?:M\.?\s*E\.?|MASTER\s+OF\s+ENGINEERING)(?=\s|$|[-,:])",
        "Master of Engineering",
        "master",
    ),
    (
        r"^(?:M\.?\s*TECH\.?|MASTER\s+OF\s+TECHNOLOGY)(?=\s|$|[-,:])",
        "Master of Technology",
        "master",
    ),
    (
        r"^(?:M\.?\s*SC\.?|MASTER\s+OF\s+SCIENCE)(?=\s|$|[-,:])",
        "Master of Science",
        "master",
    ),
    (
        r"^(?:MCA|MASTER\s+OF\s+COMPUTER\s+APPLICATIONS?)(?=\s|$|[-,:])",
        "Master of Computer Applications",
        "master",
    ),
    (
        r"^(?:MBA|MASTER\s+OF\s+BUSINESS\s+ADMINISTRATION)(?=\s|$|[-,:])",
        "Master of Business Administration",
        "master",
    ),
    (
        r"^(?:PHD|PH\.D\.?|DOCTOR\s+OF\s+PHILOSOPHY)(?=\s|$|[-,:])",
        "Doctor of Philosophy",
        "doctoral",
    ),
]


SPECIALIZATION_ALIASES = {
    "ai ml": "Artificial Intelligence and Machine Learning",
    "aiml": "Artificial Intelligence and Machine Learning",
    "artificial intelligence and machine learning":
        "Artificial Intelligence and Machine Learning",

    "cs": "Computer Science",
    "computer science": "Computer Science",

    "cse": "Computer Science and Engineering",
    "computer science and engineering":
        "Computer Science and Engineering",

    "it": "Information Technology",
    "information technology": "Information Technology",

    "ece": "Electronics and Communication Engineering",
    "electronics and communication engineering":
        "Electronics and Communication Engineering",

    "eee": "Electrical and Electronics Engineering",
    "electrical and electronics engineering":
        "Electrical and Electronics Engineering",

    "mechanical": "Mechanical Engineering",
    "mechanical engineering": "Mechanical Engineering",

    "civil": "Civil Engineering",
    "civil engineering": "Civil Engineering",

    "data science": "Data Science",
}


SKILL_ALIASES = {
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",

    "dl": "Deep Learning",
    "deep learning": "Deep Learning",

    "nlp": "Natural Language Processing",
    "natural language processing": "Natural Language Processing",

    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",

    "powerbi": "Power BI",
    "power bi": "Power BI",

    "js": "JavaScript",
    "javascript": "JavaScript",

    "ts": "TypeScript",
    "typescript": "TypeScript",

    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",

    "ms sql": "Microsoft SQL Server",
    "mssql": "Microsoft SQL Server",
    "microsoft sql server": "Microsoft SQL Server",

    "aws": "Amazon Web Services",
    "amazon web services": "Amazon Web Services",

    "gcp": "Google Cloud Platform",
    "google cloud platform": "Google Cloud Platform",

    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",

    "pytorch": "PyTorch",
    "python": "Python",
    "java": "Java",
    "sql": "SQL",
    "docker": "Docker",

    "data analysis": "Data Analysis",

    "reactjs": "React",
    "react.js": "React",
    "react": "React",

    "nodejs": "Node.js",
    "node.js": "Node.js",

    "fast api": "FastAPI",
    "fastapi": "FastAPI",
}


CERTIFICATION_ALIASES = {
    "aws certified solutions architect associate":
        "AWS Certified Solutions Architect – Associate",

    "aws solutions architect associate":
        "AWS Certified Solutions Architect – Associate",

    "aws certified developer associate":
        "AWS Certified Developer – Associate",

    "microsoft azure fundamentals":
        "Microsoft Certified: Azure Fundamentals",

    "az-900":
        "Microsoft Certified: Azure Fundamentals",

    "az 900":
        "Microsoft Certified: Azure Fundamentals",

    "google associate cloud engineer":
        "Google Cloud Associate Cloud Engineer",

    "cka":
        "Certified Kubernetes Administrator",

    "certified kubernetes administrator":
        "Certified Kubernetes Administrator",

    "pmp":
        "Project Management Professional (PMP)",

    "project management professional":
        "Project Management Professional (PMP)",

    "comptia security plus":
        "CompTIA Security+",

    "security+":
        "CompTIA Security+",
}


def clean_lookup_text(value: str) -> str:

    value = value.strip().casefold()

    value = value.replace("&", " and ")

    value = re.sub(r"[\u2013\u2014]", "-", value)

    value = re.sub(r"[.,:;()]", " ", value)

    return re.sub(r"\s+", " ", value).strip()
