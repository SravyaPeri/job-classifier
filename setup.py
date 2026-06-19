from setuptools import setup, find_packages

setup(
    name="job-classifier",
    version="1.0.0",
    description="ML-powered job seniority classification system",
    author="Surya Sravya Peri",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.11",
    install_requires=[
        "fastapi>=0.110.0",
        "uvicorn[standard]>=0.29.0",
        "scikit-learn>=1.4.0",
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "sqlalchemy>=2.0.0",
        "psycopg2-binary>=2.9.9",
        "boto3>=1.34.0",
        "pydantic>=2.6.0",
        "pydantic-settings>=2.2.0",
        "structlog>=24.1.0",
        "joblib>=1.3.0",
        "python-dotenv>=1.0.0",
        "httpx>=0.27.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.1.0",
            "pytest-asyncio>=0.23.0",
            "pytest-cov>=5.0.0",
            "httpx>=0.27.0",
            "black>=24.0.0",
            "isort>=5.13.0",
            "mypy>=1.9.0",
            "ruff>=0.3.0",
        ]
    },
)
