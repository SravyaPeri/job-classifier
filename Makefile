# Makefile
# --------
# Developer workflow shortcuts. Run any target with: make <target>
#
# Examples:
#   make setup        # first-time setup
#   make train        # full training pipeline
#   make test         # run all tests
#   make api          # start the API locally (no Docker)

.PHONY: help setup install up down logs generate train api test test-unit \
        test-integration lint format clean

# Default target: show help
help:
	@echo ""
	@echo "Job Seniority Classifier - Developer Commands"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo ""
	@echo "  Setup"
	@echo "    make setup         First-time project setup"
	@echo "    make install       Install Python dependencies"
	@echo ""
	@echo "  Infrastructure"
	@echo "    make up            Start Docker services (postgres + localstack + app)"
	@echo "    make down          Stop Docker services"
	@echo "    make logs          Stream app container logs"
	@echo ""
	@echo "  ML Pipeline"
	@echo "    make generate      Generate 1,200-sample training dataset"
	@echo "    make train         Run full training pipeline (generate + train + upload)"
	@echo "    make train-dry     Train and evaluate but skip S3 upload"
	@echo ""
	@echo "  API"
	@echo "    make api           Start FastAPI locally (without Docker)"
	@echo ""
	@echo "  Testing"
	@echo "    make test          Run all tests with coverage"
	@echo "    make test-unit     Run unit tests only"
	@echo "    make test-int      Run integration tests only"
	@echo ""
	@echo "  Code Quality"
	@echo "    make lint          Run ruff linter"
	@echo "    make format        Auto-format with black and isort"
	@echo ""
	@echo "  Cleanup"
	@echo "    make clean         Remove build artifacts and caches"
	@echo ""


# Setup

setup: install
	@cp -n .env.example .env || true
	@mkdir -p data/raw data/processed
	@echo "Setup complete. Edit .env if needed, then run: make up"

install:
	pip install -r requirements.txt
	pip install -e ".[dev]" 2>/dev/null || true


# Infrastructure
up:
	docker-compose up -d
	@echo "Waiting for services to be ready..."
	@sleep 5
	@python scripts/setup_localstack.py

down:
	docker-compose down

down-clean:
	docker-compose down -v

logs:
	docker-compose logs -f app


# ML Pipeline

generate:
	python scripts/generate_dataset.py
	@echo "Dataset generated at data/raw/job_descriptions.csv"

train: generate
	python scripts/train.py

train-dry: generate
	python scripts/train.py --dry-run


# API

api:
	uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload


# Testing

test:
	pytest tests/ --cov=src --cov-report=term-missing --cov-report=html

test-unit:
	pytest tests/unit/ -v

test-int:
	pytest tests/integration/ -v


# Code Quality

lint:
	ruff check src/ tests/

format:
	black src/ tests/ scripts/
	isort src/ tests/ scripts/


# Cleanup

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name ".coverage" -delete 2>/dev/null || true
	@echo "Clean complete."
