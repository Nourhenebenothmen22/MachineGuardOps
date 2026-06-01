.PHONY: build up train test api-down logs clean

build:
	docker compose build

up:
	docker compose up --build

train:
	docker compose up --build trainer

test:
	python -m pytest -q

logs:
	docker compose logs -f

api-down:
	docker compose down

clean:
	docker compose down -v
