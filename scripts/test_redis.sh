#!/bin/bash
# Runs the tests of everything that uses Redis against a real one. It runs in a container that is removed afterwards,
# with its data. The tests stop it and start it again, to see that the budgets survive.
#
#   scripts/test_redis.sh
#
# This needs Docker and Go.
set -euo pipefail
cd "$(dirname "$0")/.."

image=redis:8.12.2-alpine
name=llm-serving-redis-$$
password=secret-$RANDOM$RANDOM
# Docker would choose another port after a restart, so it has to be a fixed one that nobody uses.
port=16379
while (exec 3<> "/dev/tcp/127.0.0.1/$port") 2> /dev/null; do port=$((port + 1)); done

trap 'docker rm --force --volumes "$name" > /dev/null 2>&1 || true' EXIT
docker run --detach --name "$name" --publish "127.0.0.1:$port:6379" "$image" \
    redis-server --requirepass "$password" --appendonly yes > /dev/null
redis() { docker exec "$name" redis-cli --no-auth-warning -a "$password" "$@"; }
for attempt in $(seq 60); do
    [ "$(redis ping 2> /dev/null)" != PONG ] || break
    [ "$attempt" != 60 ] || { echo "Redis does not start:" >&2; docker logs "$name" >&2; exit 1; }
    sleep 0.5
done
version=$(redis info server | tr -d '\r' | sed -n 's/^redis_version://p')
echo "testing with Redis $version on port $port"

export TEST_REDIS=127.0.0.1:$port TEST_REDIS_PASSWORD=$password TEST_REDIS_CONTAINER=$name
# One package after the other, because they all stop the same server.
go test -count 1 -p 1 -v ./internal/redis ./internal/budget ./internal/gateway -run 'Commands|Password|Many|Stops|Shared|Redis' |
    grep -E '^(--- |ok |FAIL|panic)|_test\.go:'
echo "everything passed with Redis $version"
