STRATEGY ?= balanced

.PHONY: build run inference features submission validate test local-run local-inference local-test clean

build:
	docker compose build

run:
	docker compose run --rm pipeline python -m scripts.run_pipeline --mode full --strategy $(STRATEGY)

inference:
	docker compose run --rm inference python -m scripts.run_pipeline --mode inference --strategy $(STRATEGY)

features:
	docker compose run --rm features

submission: inference

validate:
	docker compose run --rm validate

test:
	docker compose run --rm test

local-run:
	python -m scripts.run_pipeline --mode full --strategy $(STRATEGY)

local-inference:
	python -m scripts.run_pipeline --mode inference --strategy $(STRATEGY)

local-test:
	python -m pytest tests -q

clean:
	rm -rf .pytest_cache