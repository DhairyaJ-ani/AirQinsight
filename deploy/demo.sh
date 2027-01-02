#!/usr/bin/env bash
# AirQ Insight on a small Kubernetes cluster on this computer: http://localhost:8080 (Ctrl+C stops the address, not the cluster).
# Needs Docker and minikube. Uses its own cluster, "airq"; other minikube clusters stay as they are.
#   deploy/demo.sh          build, start and open
#   minikube -p airq stop   stop it        minikube delete -p airq   remove it and free the disk
set -eo pipefail
cd "$(dirname "$0")/.."
export COPYFILE_DISABLE=1
K="minikube -p airq kubectl -- --context=airq"

minikube -p airq start --driver=docker --container-runtime=docker --cpus=8 --memory=6500 --keep-context
eval "$(minikube -p airq docker-env --shell bash)"  # build inside the cluster: no second copy of the images on the disk

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
# Only files that git knows or would add, so secrets and training data cannot get into an image
copy() {
  mkdir "$tmp/$1"
  (cd "$1" && git ls-files -z -co --exclude-standard | while IFS= read -r -d '' f; do if [ -f "$f" ]; then printf '%s\0' "$f"; fi; done | tar --null -T - -cf -) | tar -xf - -C "$tmp/$1"
}
copy backend; copy frontend
cat frontend/.env.local frontend/.env 2>/dev/null | grep '^NEXT_PUBLIC_GOOGLE_MAPS' | awk -F= '!seen[$1]++' > "$tmp/web" || true

docker build -t airq-backend:demo "$tmp/backend"
docker build -t airq-frontend:demo --secret "id=web,src=$tmp/web" --build-arg NEXT_PUBLIC_API_URL=http://localhost:8080 "$tmp/frontend"

$K apply -f deploy/k8s.yaml
$K rollout restart deployment/backend deployment/frontend deployment/nginx
for d in redis backend frontend nginx; do $K rollout status "deployment/$d" --timeout=300s; done
$K get pods
echo "Open http://localhost:8080"
$K port-forward service/nginx 8080:8080
