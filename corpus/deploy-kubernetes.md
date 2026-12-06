# Self-hosting on Kubernetes

A Helm chart is published for clusters running Kubernetes 1.28 or newer. The chart deploys
the API as a Deployment, the query engine as a StatefulSet, and expects Postgres and an
S3-compatible bucket to be supplied externally rather than running them in cluster.

## Sizing

Start with three API replicas and two query engine replicas. The query engine requests 4
CPUs and 8 GB per replica and does not overcommit; scheduling it onto burstable nodes causes
query timeouts under load.

## Ingress and TLS

The chart does not install an ingress controller. Supply your own and terminate TLS there.
The API expects `X-Forwarded-For` and `X-Forwarded-Proto` to be set by the proxy, otherwise
audit logs record the proxy address instead of the client address.
