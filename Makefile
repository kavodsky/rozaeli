.PHONY: help install install-dev install-kernel run dev clean format lint check test notebook

help: ## Show this help message
	@echo 'Usage: make [target]'
	@echo ''
	@echo 'Available targets:'
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install dependencies using uv
	uv sync

install-dev: ## Install dependencies including dev tools
	uv sync --extra dev

install-kernel: ## Install Jupyter kernel for this project
	uv run python -m ipykernel install --user --name rosaeli --display-name "Python (rosaeli)"

run: ## Run the FastAPI application
	uv run uvicorn src.app:app --host 0.0.0.0 --port 8000

dev: ## Run the FastAPI application in development mode with auto-reload
	uv run uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload

clean: ## Clean cache and temporary files
	find . -type d -name __pycache__ -exec rm -r {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -r {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -r {} + 2>/dev/null || true

format: ## Format code using ruff
	uv run ruff format src/

lint: ## Lint code using flake8
	uv run flake8 src/

check: format lint ## Format and lint code

test: ## Run tests (placeholder - add tests if needed)
	@echo "Tests not configured yet"

notebook: ## Launch Jupyter notebook
	uv run jupyter notebook notebooks/

