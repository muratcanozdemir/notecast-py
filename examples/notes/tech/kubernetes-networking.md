# Kubernetes networking

Tags: tech, kubernetes

Every pod gets its own IP. A Service gives a stable virtual IP and DNS
name in front of a changing set of pods, selected by labels. Ingress
routes external HTTP traffic to Services.

NetworkPolicies are allow-lists: once a pod is selected by any policy,
everything not explicitly allowed is dropped.
