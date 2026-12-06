# Latence de l'API (POST /predict)

Mesure locale (MacBook, uvicorn, 300 requêtes séquentielles après 10 requêtes d'échauffement) :
p50 = 5,3 ms, p95 = 6,3 ms, p99 = 6,8 ms, max = 7,2 ms.
La première requête après démarrage est plus lente (environ 260 ms, initialisation).
Commande : python scripts/measure_latency.py
