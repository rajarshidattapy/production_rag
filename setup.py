"""Package setup for Production-Grade RAG."""

from setuptools import find_packages, setup

SQL_PARSER = "sqlglot>=26,<28"
SQL_BINARY = [SQL_PARSER, "psycopg[binary,pool]>=3.2,<4"]

setup(
    name="production-grade-rag",
    version="1.1.0",
    description="Production-Grade Retrieval-Augmented Generation pipeline",
    long_description=open("README.md").read() if __import__("os").path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    author="RAG Team",
    packages=find_packages(where=".", include=["src", "src.*"]),
    python_requires=">=3.11",
    install_requires=[
        "pydantic>=2.0.0",
        "pydantic-settings>=2.0.0",
        "python-dotenv>=1.0.0",
        "pypdf>=3.0.0",
        "chromadb>=0.4.0",
        "sentence-transformers>=2.2.0",
        "numpy>=1.24.0",
        "openai>=1.0.0",
        "psycopg[binary,pool]>=3.2,<4",
        "redis[hiredis]>=7.3,<9",
        "pika>=1.3.2,<2",
        "confluent-kafka>=2.16.1,<3",
    ],
    extras_require={
        "celery": ["celery[redis]>=5.6,<6"],
        "anthropic": ["anthropic>=0.30.0"],
        "deepeval": ["deepeval>=4.3.7,<4.4", "huggingface-hub<2"],
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0", "tqdm>=4.65.0", "rank-bm25>=0.2.2"],
        "monitoring": [
            "opentelemetry-sdk>=1.30",
            "opentelemetry-exporter-otlp-proto-http>=1.30",
        ],
        "sql": SQL_BINARY,
        "sql-system": [SQL_PARSER, "psycopg[c]>=3.2,<4"],
        "all": ["anthropic>=0.30.0", "tqdm>=4.65.0", *SQL_BINARY],
    },
    classifiers=[
        "Programming Language :: Python :: 3.11",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
