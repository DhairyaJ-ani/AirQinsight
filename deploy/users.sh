#!/usr/bin/env bash
# Simulated users (k6) on the cluster of deploy/demo.sh, started inside the cluster. First run downloads the k6 image (about 360 MB).
#   deploy/users.sh                          30 users and 2 real browsers
#   USERS=50 BROWSERS=0 THINK=1 deploy/users.sh
#   COPIES=1 deploy/users.sh                 with one copy of the backend (put it back with COPIES=3)
set -eo pipefail
cd "$(dirname "$0")"
K="minikube -p airq kubectl -- --context=airq"
if [ -n "$COPIES" ]; then
  $K scale deployment/backend --replicas="$COPIES"
  $K rollout status deployment/backend --timeout=300s
  $K wait --for=delete pod -l app=backend --field-selector=status.phase!=Running --timeout=60s 2>/dev/null || true
fi
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
$K create configmap k6-users --from-file=users.js --dry-run=client -o yaml | $K apply -f -
$K delete job k6-users --ignore-not-found
$K apply -f - <<YAML
apiVersion: batch/v1
kind: Job
metadata: {name: k6-users}
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: k6
          image: grafana/k6:latest-with-browser
          imagePullPolicy: IfNotPresent
          args: [run, --quiet, --no-usage-report, /test/users.js]
          env:
            - {name: USERS, value: "${USERS:-30}"}
            - {name: BROWSERS, value: "${BROWSERS:-2}"}
            - {name: THINK, value: "${THINK:-2}"}
            # the site is built for localhost:8080; inside the cluster that address is nginx
            - {name: K6_BROWSER_ARGS, value: "no-sandbox,disable-dev-shm-usage,host-resolver-rules=MAP localhost:8080 nginx:8080"}
          volumeMounts: [{name: test, mountPath: /test}]
      volumes: [{name: test, configMap: {name: k6-users}}]
YAML
$K wait --for=condition=ready pod -l job-name=k6-users --timeout=600s || true
$K logs -f job/k6-users
echo "answers per copy of the backend, from nginx:"
$K logs deployment/nginx --since-time="$START" | grep -o 'copy=[0-9.:]*' | sort | uniq -c || true
# the job fails when a page or an answer was wrong
$K wait --for=condition=complete job/k6-users --timeout=15s >/dev/null || { echo "Some checks failed, see WRONG above"; exit 1; }
