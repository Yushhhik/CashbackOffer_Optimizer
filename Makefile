.PHONY: build synth run features submission validate test local-run local-test clean

build:
	docker compose build
synth:
	docker compose --profile tools run --rm synth
run:
	docker compose run --rm pipeline
features:
	docker compose run --rm features
submission:
	docker compose run --rm submission
validate:
	docker compose run --rm validate
test:
	docker compose --profile tools run --rm test

local-run:
	python scripts/build_features.py && python scripts/generate_submission.py && python scripts/validate_submission.py
local-test:
	python -m pytest -q

clean:
	rm -rf output/* data/processed/* .pytest_cache
