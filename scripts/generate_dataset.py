#!/usr/bin/env python3
"""Generates a labeled dataset of synthetic job descriptions for training."""

import argparse
import csv
import random
import sys
from pathlib import Path

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings

RANDOM_SEED = settings.random_seed


# Template components

COMPANIES = [
    "Acme Corp", "DataStream Inc", "CloudPeak Technologies", "NexGen Solutions",
    "Vertex Analytics", "Orbis Software", "Pinnacle Systems", "Apex Digital",
    "Meridian Tech", "Horizon Labs", "Catalyst Engineering", "Vantage AI",
    "Stratos Platform", "Prism Data", "Forge Technologies", "Beacon Systems",
]

TECH_STACKS = [
    "Python, Django, PostgreSQL",
    "Python, Flask, MySQL",
    "Java, Spring Boot, PostgreSQL",
    "Python, FastAPI, MongoDB",
    "Go, gRPC, PostgreSQL",
    "Python, Celery, Redis",
    "TypeScript, Node.js, PostgreSQL",
    "Python, Pandas, Spark",
    "Scala, Spark, Kafka",
    "Python, scikit-learn, AWS",
]

BENEFITS = [
    "competitive salary and equity package",
    "health, dental, and vision insurance",
    "flexible remote-friendly work policy",
    "401(k) with company matching",
    "generous PTO and parental leave",
    "annual learning and development budget",
]

# Entry-level templates

ENTRY_OPENERS = [
    "We are looking for an entry-level Software Engineer to join our growing team.",
    "This is an excellent opportunity for a junior developer to launch their career.",
    "We're hiring a junior engineer ready to grow and learn in a fast-paced environment.",
    "Are you a recent graduate looking for your first engineering role?",
    "We're seeking a motivated entry-level developer to contribute to our platform.",
    "Join us as an associate software engineer and kickstart your career in tech.",
    "We have an exciting opportunity for someone just starting their engineering journey.",
    "We're building out our engineering team and looking for junior talent to grow with us.",
]

ENTRY_REQUIREMENTS = [
    "Bachelor's degree in Computer Science, Engineering, or a related field (or equivalent experience).",
    "0-2 years of professional software development experience or strong internship background.",
    "1-2 years of experience with {stack}.",
    "Solid understanding of data structures and algorithms from coursework or self-study.",
    "Familiarity with version control (Git) and collaborative development workflows.",
    "Exposure to SQL and basic database concepts.",
    "Strong problem-solving skills and eagerness to learn.",
    "Experience with {stack} through academic projects, internships, or personal projects.",
    "Good communication skills and ability to ask the right questions.",
    "Ability to work collaboratively with a supportive senior engineering team.",
]

ENTRY_RESPONSIBILITIES = [
    "Contribute to feature development under the guidance of senior engineers.",
    "Write clean, well-tested code following team standards and code review feedback.",
    "Fix bugs and investigate issues in our production systems.",
    "Write unit tests and participate in code reviews.",
    "Learn and adopt our technology stack: {stack}.",
    "Attend engineering standups, sprint planning, and retrospectives.",
    "Document your work and maintain technical runbooks.",
    "Collaborate with product and design to understand requirements.",
    "Gradually take on more ownership as your skills develop.",
    "Contribute to open source tools the team uses.",
]

# Mid-level templates

MID_OPENERS = [
    "We're looking for a Software Engineer with 3-5 years of experience to join our backend team.",
    "We need a mid-level engineer who can own features end-to-end with minimal supervision.",
    "Seeking an experienced engineer (2-4 years) to contribute to our platform infrastructure.",
    "We're growing our engineering team and looking for an engineer with solid production experience.",
    "This role is ideal for an engineer who has shipped production features and is ready for more.",
    "We're hiring a Software Engineer II to help scale our data processing systems.",
    "Looking for an intermediate engineer to join our cross-functional product team.",
    "We want engineers who have been around the block, shipped features, debugged production issues.",
]

MID_REQUIREMENTS = [
    "3-5 years of professional software development experience.",
    "Strong proficiency in {stack}.",
    "Experience designing and building RESTful APIs.",
    "Solid understanding of relational databases, indexing, and query optimization.",
    "Experience with CI/CD pipelines and deployment workflows (Docker, GitHub Actions, Jenkins).",
    "Ability to independently debug and resolve production incidents.",
    "Familiarity with distributed systems concepts (caching, message queues, eventual consistency).",
    "Experience working in Agile environments with cross-functional teams.",
    "Track record of delivering features with good test coverage.",
    "2+ years working with cloud platforms (AWS, GCP, or Azure).",
]

MID_RESPONSIBILITIES = [
    "Own the full development lifecycle for assigned features: design, build, test, deploy.",
    "Participate in technical design discussions and contribute to architecture decisions.",
    "Mentor junior engineers and conduct code reviews.",
    "Improve system reliability through better monitoring, testing, and documentation.",
    "Collaborate with product managers to refine requirements and estimate effort.",
    "Investigate and resolve production incidents with root cause analysis.",
    "Identify and pay down technical debt in your area of ownership.",
    "Contribute to engineering standards and best practices.",
    "Work across the stack when needed to unblock teammates.",
    "Participate in on-call rotation and incident response.",
]

# Senior-level templates

SENIOR_OPENERS = [
    "We're seeking a Senior Software Engineer to lead technical initiatives across our platform.",
    "We need a senior engineer who can drive architectural decisions and mentor a team of 3-5 engineers.",
    "This is a high-impact senior engineering role at a fast-growing company.",
    "We're looking for a Staff or Senior Engineer to shape the technical direction of our backend systems.",
    "Join us as a senior engineer and own critical infrastructure serving millions of users.",
    "We need a principal-level engineer to drive scalability and reliability across our data platform.",
    "Seeking a senior engineer with 7+ years of experience to lead our platform engineering efforts.",
    "We're hiring a senior software engineer to tackle our hardest technical challenges.",
]

SENIOR_REQUIREMENTS = [
    "7+ years of professional software engineering experience.",
    "5+ years of experience with {stack} in production environments at scale.",
    "Demonstrated experience designing distributed systems that serve high traffic.",
    "Strong background in system design: databases, caching, message queues, service decomposition.",
    "Experience leading technical projects across multiple teams or stakeholders.",
    "Track record of mentoring junior and mid-level engineers.",
    "Deep understanding of database internals, query optimization, and schema design.",
    "Experience with cloud-native architectures (Kubernetes, serverless, event-driven systems).",
    "10+ years of experience building and operating production software systems.",
    "Expertise in at least one and familiarity with multiple of: {stack}.",
    "Experience with observability: metrics, tracing, structured logging, SLO design.",
]

SENIOR_RESPONSIBILITIES = [
    "Lead the design and implementation of major platform capabilities.",
    "Define technical standards and drive engineering best practices across the team.",
    "Partner with engineering managers and product leaders on roadmap planning.",
    "Mentor engineers at all levels and contribute to hiring decisions.",
    "Architect scalable, fault-tolerant systems capable of handling 10x growth.",
    "Drive cross-team technical initiatives from proposal through delivery.",
    "Represent engineering in cross-functional discussions with product, design, and leadership.",
    "Own system reliability: define SLOs, lead incident reviews, build runbooks.",
    "Evaluate and introduce new technologies to improve team productivity.",
    "Contribute to the engineering blog and external technical community.",
    "Provide technical leadership during critical production incidents.",
]

# Closers (shared across levels)

CLOSERS = [
    "We offer {benefit1} and {benefit2}.",
    "{company} is an equal opportunity employer. We value diversity and inclusion.",
    "If this sounds like you, we'd love to hear from you. Apply today.",
    "Our team is fully remote-friendly with offices in San Francisco, New York, and London.",
    "We move fast and ship often, you'll have real impact from day one.",
    "Join a team of passionate engineers who care deeply about code quality and user experience.",
]


def _generate_jd(label: str, rng: random.Random) -> str:
    stack = rng.choice(TECH_STACKS)
    company = rng.choice(COMPANIES)
    benefit1, benefit2 = rng.sample(BENEFITS, 2)

    def fill(template: str) -> str:
        return template.format(stack=stack, company=company, benefit1=benefit1, benefit2=benefit2)


    if label == "entry":
        openers = ENTRY_OPENERS
        requirements = ENTRY_REQUIREMENTS
        responsibilities = ENTRY_RESPONSIBILITIES
    elif label == "mid":
        openers = MID_OPENERS
        requirements = MID_REQUIREMENTS
        responsibilities = MID_RESPONSIBILITIES
    else:
        openers = SENIOR_OPENERS
        requirements = SENIOR_REQUIREMENTS
        responsibilities = SENIOR_RESPONSIBILITIES

    opener = fill(rng.choice(openers))
    reqs = [fill(r) for r in rng.sample(requirements, k=rng.randint(4, 6))]
    resps = [fill(r) for r in rng.sample(responsibilities, k=rng.randint(4, 6))]
    closer = fill(rng.choice(CLOSERS))

    sections = [
        opener,
        f"\nAbout {company}:\n{company} is a technology company building innovative software solutions.\n",
        "\nWhat You'll Do:\n" + "\n".join(f"• {r}" for r in resps),
        "\nWhat We're Looking For:\n" + "\n".join(f"• {r}" for r in reqs),
        f"\n{closer}",
    ]

    return "\n".join(sections)


def generate_dataset(
    output_path: Path,
    count: int = 1200,
    seed: int = RANDOM_SEED,
) -> None:
    """
    Generate a balanced labeled dataset and write it to a CSV file.

    Parameters
    ----------
    output_path : Path
        Where to write the CSV file.
    count : int
        Total number of samples (evenly split across 3 labels).
    seed : int
        Random seed for reproducibility.
    """
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    per_class = count // len(settings.seniority_labels)
    rows = []

    for label in settings.seniority_labels:
        for _ in range(per_class):
            text = _generate_jd(label, rng)
            rows.append({"text": text, "label": label})

    # Shuffle so CSV isn't grouped by label
    rng.shuffle(rows)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)

    label_counts = {}
    for row in rows:
        label_counts[row["label"]] = label_counts.get(row["label"], 0) + 1

    print(f"Dataset generated: {output_path}")
    print(f"  Total samples : {len(rows)}")
    print(f"  Distribution  : {label_counts}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic job description dataset")
    parser.add_argument(
        "--output", default="data/raw/job_descriptions.csv",
        help="Output CSV file path (default: data/raw/job_descriptions.csv)"
    )
    parser.add_argument(
        "--count", type=int, default=1200,
        help="Total number of samples to generate (default: 1200)"
    )
    args = parser.parse_args()

    generate_dataset(Path(args.output), count=args.count)
