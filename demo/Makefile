# Pawn demo: an isolated Pawn with fictional data (see README.md).
RUN = ../.venv/bin/python run.py
COMPOSE = docker compose -f docker-compose.yml

.PHONY: up guard migrate seed serve

up:
	$(COMPOSE) up -d --wait postgres
	$(COMPOSE) up -d s3

guard:
	$(RUN)

migrate:
	$(RUN) alembic -c alembic.ini upgrade head

seed:
	$(RUN) python demo/seed.py

serve:
	$(RUN) pawn-server serve --no-queue

# The demo serves its own portal build; portal/dist belongs to the live server.
.PHONY: portal shots
portal:
	cd ../portal && npx vite build -c vite.demo.config.ts

shots:
	$(RUN) python demo/shots/shoot.py
