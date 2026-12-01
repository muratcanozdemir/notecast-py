# Kubernetes pods

Tags: tech, kubernetes

A pod is the smallest deployable unit: one or more containers sharing a
network namespace and volumes. Pods are disposable; a Deployment keeps the
desired number of replicas running and replaces pods that die.

- `kubectl get pods -o wide` shows which node each pod landed on.
- Liveness probes restart a stuck container; readiness probes keep traffic
  away until it is ready.
