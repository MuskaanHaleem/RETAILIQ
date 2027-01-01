#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export COMPOSE_PROJECT_NAME=ideas-retail
test -s .env
chmod 600 .env
docker compose config --quiet
docker compose build --pull
docker compose run --rm --no-deps api python -m app.preflight
docker compose run --rm --no-deps -v "$PWD/verify.py:/srv/verify.py:ro" -v "$PWD/reference94.py:/srv/reference94.py:ro" api python verify.py --live
docker compose run --rm --no-deps -v "$PWD/ops/reconcile_campaigns.py:/srv/reconcile_campaigns.py:ro" -v "$PWD/reference94.py:/srv/reference94.py:ro" api python reconcile_campaigns.py reference94.py
docker compose up -d --force-recreate --wait --wait-timeout 180
url=http://127.0.0.1:8080
curl --retry 6 --retry-connrefused --retry-delay 2 -fsS "$url/api/health"
curl -fsS "$url/" | grep -q 'id="root"'
curl -fsS "$url/api/auth/me" | python3 -c 'import json,sys; d=json.load(sys.stdin);sys.exit(0 if d.get("mode")=="live" and d.get("authenticated") is False else 1)'
for endpoint in admin overview store-leaders; do
  test "$(curl -sS -o /dev/null -w '%{http_code}' "$url/api/$endpoint")" = 401
done
echo "Local checks passed. Complete the HTTPS and Microsoft acceptance checks in DEPLOY.md."
