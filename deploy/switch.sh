#!/bin/sh
# Déploie le champion courant sur la couleur inactive, vérifie /health, bascule le trafic.
set -eu
cd "$(dirname "$0")/.."

active=$(docker compose exec -T nginx sed -nE 's/.*api-(blue|green).*/\1/p' /etc/nginx/conf.d/default.conf)
target=$([ "$active" = blue ] && echo green || echo blue)
series=$(${PYTHON:-python} -c "import json; r = json.load(open('reports/train_metrics.json')); print(str(r['models'][r['champion']]['type'] == 'series').lower())")

WITH_SERIES="$series" docker compose build "api-$target"
docker compose up -d --wait "api-$target"
docker compose exec -T nginx sh -c "sed -i -E 's/api-(blue|green)/api-$target/' /etc/nginx/conf.d/default.conf && nginx -t && nginx -s reload"
echo "Trafic basculé : api-$active -> api-$target"
