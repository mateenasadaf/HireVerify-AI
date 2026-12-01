
import json
import random
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
)

# ==========================================================
# CONFIGURATION
# ==========================================================

SEED = 42
NUM_CANDIDATES = 100

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RESUME_DIR = DATA_DIR / "raw" / "resumes"
TRANSCRIPT_DIR = DATA_DIR / "raw" / "transcripts"
CERTIFICATE_DIR = DATA_DIR / "raw" / "certificates"
JOB_DIR = DATA_DIR / "raw" / "job_descriptions"
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"

rng = random.Random(SEED)

# ==========================================================
# SYNTHETIC DATA
# ==========================================================

FIRST_NAMES = [
    "Aarav", "Ananya", "Ishita", "Rohan", "Meera",
    "Arjun", "Kavya", "Aditya", "Diya", "Rahul",
    "Neha", "Karan", "Priya", "Vihaan", "Aditi",
    "Sanjay", "Nisha", "Kabir", "Tara", "Dev"
]

LAST_NAMES = [
    "Sharma", "Rao", "Mehta", "Kapoor", "Iyer",
    "Nair", "Patel", "Verma", "Reddy", "Joshi",
    "Malhotra", "Das", "Menon", "Gupta", "Shah"
]

INSTITUTIONS = [
    "Northbridge Institute of Technology",
    "Westlake University",
    "Greenfield College of Engineering",
    "Summit Institute of Science",
    "Riverdale Technical University"
]

DEGREES = [
    "B.E. Computer Science",
    "B.Tech Information Technology",
    "B.E. Artificial Intelligence and Machine Learning",
    "B.Sc. Computer Science",
    "M.Sc. Data Science"
]

SKILL_POOL = [
    "Python", "Java", "SQL", "Machine Learning",
    "Deep Learning", "TensorFlow", "PyTorch",
    "Scikit-learn", "Pandas", "NumPy",
    "React", "JavaScript", "FastAPI",
    "Docker", "Git", "NLP",
    "Computer Vision", "Data Analysis",
    "Statistics", "Power BI"
]

PROJECT_POOL = [
    "Customer Churn Prediction",
    "Bank Fraud Detection System",
    "Sentiment Analysis Application",
    "Image Classification System",
    "Sales Forecasting Dashboard",
    "Document Intelligence Application",
    "Recommendation Engine",
    "Student Performance Analysis"
]

# ==========================================================
# JOB DESCRIPTIONS
# ==========================================================

JOB_DESCRIPTIONS = [
    {
        "job_id": "JOB001",
        "title": "Machine Learning Engineer",
        "department": "Artificial Intelligence",
        "required_skills": [
            "Python", "Machine Learning",
            "Scikit-learn", "SQL"
        ],
        "preferred_skills": [
            "Deep Learning", "PyTorch", "NLP"
        ],
        "eligible_degrees": [
            "B.E. Computer Science",
            "B.Tech Information Technology",
            "B.E. Artificial Intelligence and Machine Learning",
            "B.Sc. Computer Science",
            "M.Sc. Data Science"
        ]
    },
    {
        "job_id": "JOB002",
        "title": "Data Analyst",
        "department": "Data and Analytics",
        "required_skills": [
            "Python", "SQL", "Statistics",
            "Data Analysis"
        ],
        "preferred_skills": [
            "Power BI", "Pandas", "NumPy"
        ],
        "eligible_degrees": [
            "B.E. Computer Science",
            "B.Tech Information Technology",
            "B.E. Artificial Intelligence and Machine Learning",
            "B.Sc. Computer Science",
            "M.Sc. Data Science"
        ]
    },
    {
        "job_id": "JOB003",
        "title": "Backend Developer",
        "department": "Software Engineering",
        "required_skills": [
            "Python", "Java", "SQL", "FastAPI"
        ],
        "preferred_skills": [
            "Docker", "Git"
        ],
        "eligible_degrees": [
            "B.E. Computer Science",
            "B.Tech Information Technology",
            "B.E. Artificial Intelligence and Machine Learning"
        ]
    },
    {
        "job_id": "JOB004",
        "title": "Frontend Developer",
        "department": "Product Engineering",
        "required_skills": [
            "JavaScript", "React", "Git"
        ],
        "preferred_skills": [
            "Python", "SQL"
        ],
        "eligible_degrees": [
            "B.E. Computer Science",
            "B.Tech Information Technology",
            "B.E. Artificial Intelligence and Machine Learning",
            "B.Sc. Computer Science"
        ]
    },
    {
        "job_id": "JOB005",
        "title": "AI Research Intern",
        "department": "Research",
        "required_skills": [
            "Python", "Machine Learning", "Statistics"
        ],
        "preferred_skills": [
            "Deep Learning", "PyTorch", "NLP"
        ],
        "eligible_degrees": [
            "B.E. Computer Science",
            "B.E. Artificial Intelligence and Machine Learning",
            "B.Tech Information Technology",
            "M.Sc. Data Science"
        ]
    }
]

# ==========================================================
# PDF GENERATION
# ==========================================================

styles = getSampleStyleSheet()

styles.add(
    ParagraphStyle(
        name="DocumentTitle",
        parent=styles["Title"],
        fontSize=17,
        leading=22,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#24476B"),
        spaceAfter=15
    )
)

styles.add(
    ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#24476B"),
        spaceBefore=9,
        spaceAfter=5
    )
)

styles.add(
    ParagraphStyle(
        name="DocumentBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        spaceAfter=4
    )
)


def create_pdf(file_path, title, sections):
    """Create a readable synthetic PDF using ReportLab."""

    file_path.parent.mkdir(parents=True, exist_ok=True)

    document = SimpleDocTemplate(
        str(file_path),
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    story = [
        Paragraph(escape(title), styles["DocumentTitle"])
    ]

    for heading, lines in sections:
        story.append(
            Paragraph(
                escape(heading),
                styles["SectionHeading"]
            )
        )

        for line in lines:
            story.append(
                Paragraph(
                    escape(str(line)),
                    styles["DocumentBody"]
                )
            )

        story.append(Spacer(1, 4))

    document.build(story)


# ==========================================================
# GENERATE JOB DESCRIPTION PDFs
# ==========================================================

def generate_job_descriptions():
    JOB_DIR.mkdir(parents=True, exist_ok=True)

    for job in JOB_DESCRIPTIONS:
        sections = [
            ("Job Information", [
                f"Job ID: {job['job_id']}",
                f"Position: {job['title']}",
                f"Department: {job['department']}"
            ]),
            ("Required Skills", job["required_skills"]),
            ("Preferred Skills", job["preferred_skills"]),
            ("Eligible Degree Programs", job["eligible_degrees"])
        ]

        create_pdf(
            JOB_DIR / f"{job['job_id']}.pdf",
            job["title"],
            sections
        )

    with open(
        JOB_DIR / "job_descriptions.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(JOB_DESCRIPTIONS, file, indent=4)


# ==========================================================
# CANDIDATE GENERATION
# ==========================================================

def generate_candidate(candidate_number):

    candidate_id = f"CAND{candidate_number:04d}"

    name = (
        f"{rng.choice(FIRST_NAMES)} "
        f"{rng.choice(LAST_NAMES)}"
    )

    email = f"candidate{candidate_number:04d}@example.com"

    degree = rng.choice(DEGREES)
    institution = rng.choice(INSTITUTIONS)

    graduation_year = rng.randint(2022, 2026)

    cgpa = round(rng.uniform(6.5, 9.8), 2)

    skills = rng.sample(SKILL_POOL, k=8)

    projects = rng.sample(PROJECT_POOL, k=3)

    job = rng.choice(JOB_DESCRIPTIONS)

    # ------------------------------------------------------
    # Controlled discrepancy injection
    # ------------------------------------------------------

    anomaly = None

    if rng.random() < 0.30:

        anomaly = rng.choice([
            "certificate_name_mismatch",
            "certificate_year_mismatch",
            "certificate_degree_mismatch",
            "transcript_cgpa_mismatch"
        ])

    # Resume values represent the canonical profile.
    resume_truth = {
        "name": name,
        "email": email,
        "degree": degree,
        "institution": institution,
        "graduation_year": graduation_year,
        "cgpa": cgpa,
        "skills": skills,
        "projects": projects
    }

    transcript_truth = {
        "name": name,
        "degree": degree,
        "institution": institution,
        "cgpa": cgpa,
        "graduation_year": graduation_year
    }

    certificate_truth = {
        "name": name,
        "degree": degree,
        "institution": institution,
        "graduation_year": graduation_year
    }

    injected_issues = []

    # Change certificate name.
    if anomaly == "certificate_name_mismatch":

        certificate_truth["name"] = (
            " ".join(name.split()[::-1])
        )

        injected_issues.append({
            "type": anomaly,
            "field": "name",
            "expected": name,
            "observed": certificate_truth["name"]
        })

    # Change certificate graduation year.
    elif anomaly == "certificate_year_mismatch":

        certificate_truth["graduation_year"] = (
            graduation_year - 1
        )

        injected_issues.append({
            "type": anomaly,
            "field": "graduation_year",
            "expected": graduation_year,
            "observed": certificate_truth["graduation_year"]
        })

    # Change certificate degree.
    elif anomaly == "certificate_degree_mismatch":

        alternatives = [
            item for item in DEGREES
            if item != degree
        ]

        certificate_truth["degree"] = rng.choice(alternatives)

        injected_issues.append({
            "type": anomaly,
            "field": "degree",
            "expected": degree,
            "observed": certificate_truth["degree"]
        })

    # Change transcript CGPA.
    elif anomaly == "transcript_cgpa_mismatch":

        transcript_truth["cgpa"] = round(
            min(cgpa + 0.5, 10.0), 2
        )

        injected_issues.append({
            "type": anomaly,
            "field": "cgpa",
            "expected": cgpa,
            "observed": transcript_truth["cgpa"]
        })

    # ------------------------------------------------------
    # Resume PDF
    # ------------------------------------------------------

    resume_sections = [
        ("Personal Information", [
            f"Candidate ID: {candidate_id}",
            f"Name: {resume_truth['name']}",
            f"Email: {resume_truth['email']}"
        ]),
        ("Education", [
            f"Degree: {degree}",
            f"Institution: {institution}",
            f"Graduation Year: {graduation_year}",
            f"CGPA: {cgpa}/10"
        ]),
        ("Technical Skills", skills),
        ("Academic Projects", projects),
        ("Application Details", [
            f"Applied Position: {job['title']}",
            f"Job ID: {job['job_id']}"
        ])
    ]

    resume_path = RESUME_DIR / f"{candidate_id}_resume.pdf"

    create_pdf(
        resume_path,
        "Candidate Resume",
        resume_sections
    )

    # ------------------------------------------------------
    # Transcript PDF
    # ------------------------------------------------------

    semester_results = [
        f"Semester {i}: {round(rng.uniform(6.5, 10), 2)}"
        for i in range(1, 9)
    ]

    transcript_sections = [
        ("Student Information", [
            f"Candidate ID: {candidate_id}",
            f"Name: {transcript_truth['name']}",
            f"Institution: {transcript_truth['institution']}"
        ]),
        ("Academic Information", [
            f"Degree: {transcript_truth['degree']}",
            f"Graduation Year: {transcript_truth['graduation_year']}",
            f"Final CGPA: {transcript_truth['cgpa']}/10"
        ]),
        ("Semester Results", semester_results)
    ]

    transcript_path = (
        TRANSCRIPT_DIR / f"{candidate_id}_transcript.pdf"
    )

    create_pdf(
        transcript_path,
        "Academic Transcript",
        transcript_sections
    )

    # ------------------------------------------------------
    # Degree certificate PDF
    # ------------------------------------------------------

    certificate_sections = [
        ("Certificate Information", [
            f"Certificate ID: CERT{candidate_number:04d}",
            f"Candidate ID: {candidate_id}",
            f"Name: {certificate_truth['name']}",
            f"Degree Awarded: {certificate_truth['degree']}",
            f"Institution: {certificate_truth['institution']}",
            f"Year of Graduation: {certificate_truth['graduation_year']}"
        ])
    ]

    certificate_path = (
        CERTIFICATE_DIR / f"{candidate_id}_certificate.pdf"
    )

    create_pdf(
        certificate_path,
        "Degree Completion Certificate",
        certificate_sections
    )

    # ------------------------------------------------------
    # Ground truth
    # ------------------------------------------------------

    return {
        "candidate_id": candidate_id,

        "canonical_profile": resume_truth,

        "job_id": job["job_id"],

        "job_title": job["title"],

        "document_paths": {
            "resume": str(resume_path.relative_to(ROOT)),
            "transcript": str(transcript_path.relative_to(ROOT)),
            "certificate": str(certificate_path.relative_to(ROOT))
        },

        "document_truth": {
            "resume": resume_truth,
            "transcript": transcript_truth,
            "certificate": certificate_truth
        },

        "injected_issues": injected_issues,

        "expected_status": (
            "REQUIRES_REVIEW"
            if injected_issues
            else "NO_SYNTHETIC_DISCREPANCY"
        )
    }


# ==========================================================
# MAIN DATASET GENERATOR
# ==========================================================

def main():

    directories = [
        RESUME_DIR,
        TRANSCRIPT_DIR,
        CERTIFICATE_DIR,
        JOB_DIR,
        GROUND_TRUTH_DIR
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    print("\n====================================")
    print("       HIREVERIFY AI")
    print("   SYNTHETIC DATASET GENERATOR")
    print("====================================\n")

    print("Generating job descriptions...")

    generate_job_descriptions()

    candidates = []

    for i in range(1, NUM_CANDIDATES + 1):

        candidate = generate_candidate(i)

        candidates.append(candidate)

        if i % 10 == 0:
            print(f"Generated {i}/{NUM_CANDIDATES} candidates")

    # Save complete ground truth.

    truth_path = (
        GROUND_TRUTH_DIR / "candidate_ground_truth.json"
    )

    with open(truth_path, "w", encoding="utf-8") as file:
        json.dump(candidates, file, indent=4)

    # Save dataset summary.

    issue_counts = {}

    for candidate in candidates:
        for issue in candidate["injected_issues"]:

            issue_type = issue["type"]

            issue_counts[issue_type] = (
                issue_counts.get(issue_type, 0) + 1
            )

    total_issues = sum(issue_counts.values())

    summary = {
        "project": "HireVerify AI",
        "random_seed": SEED,
        "total_candidates": NUM_CANDIDATES,
        "total_resumes": NUM_CANDIDATES,
        "total_transcripts": NUM_CANDIDATES,
        "total_certificates": NUM_CANDIDATES,
        "total_job_descriptions": len(JOB_DESCRIPTIONS),
        "candidates_with_injected_issues": sum(
            bool(c["injected_issues"]) for c in candidates
        ),
        "total_injected_issues": total_issues,
        "issue_breakdown": issue_counts,
        "ground_truth_file": str(truth_path.relative_to(ROOT))
    }

    with open(
        GROUND_TRUTH_DIR / "dataset_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    # Print final report.

    print("\n====================================")
    print("       DATASET GENERATION DONE")
    print("====================================")

    print(f"Candidates: {NUM_CANDIDATES}")
    print(f"Resumes: {NUM_CANDIDATES}")
    print(f"Transcripts: {NUM_CANDIDATES}")
    print(f"Certificates: {NUM_CANDIDATES}")
    print(f"Job descriptions: {len(JOB_DESCRIPTIONS)}")

    print(
        "Candidates with issues:",
        summary["candidates_with_injected_issues"]
    )

    print("Total injected issues:", total_issues)

    print("\nIssue breakdown:")

    for issue, count in issue_counts.items():
        print(f"  {issue}: {count}")

    print("\nGround truth saved at:")
    print(truth_path)

    print("\nDataset generation successful!")


if __name__ == "__main__":
    main()
