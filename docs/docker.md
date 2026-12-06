# Conteneurisation

- Image : `noshow-api:1.0` (python:3.11-slim, utilisateur non-root, HEALTHCHECK).
- Ordre des couches : requirements d'abord (cache pip), puis code, puis modèle.
- Build : `docker build -t noshow-api:1.0 .`
- Run : `docker run -d --name noshow-api -p 8001:8000 -e API_KEY=<clé> noshow-api:1.0`
- La clé API n'est jamais dans l'image : elle est passée par variable d'environnement.
