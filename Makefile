.PHONY: install dev test lint typecheck check eval docker-build docker-run

install:
	uv sync --extra dev

dev:
	uvicorn app.main:create_app --factory --reload --port 8000

test:
	pytest -q

lint:
	ruff check app tests evals && ruff format --check app tests evals

typecheck:
	mypy app

check: lint typecheck test

eval:
	python -m evals.run_evals

docker-build:
	docker build -t country-agent .

docker-run:
	docker run --rm -p 8000:8000 --env-file .env country-agent
