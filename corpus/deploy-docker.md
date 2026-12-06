# Self-hosting with Docker

The self-hosted distribution ships as a Docker Compose bundle containing the API, the query
engine, a Postgres instance for metadata and a MinIO instance for object storage.

## Requirements

A host with 8 CPUs and 16 GB of memory runs a single node comfortably. The bundle requires
Docker Engine 24 or newer and Compose v2. Storage should be a local SSD volume; network file
systems are not supported for the metadata volume.

## Upgrades

Upgrade by pulling the new image tags and running `docker compose up -d`. Migrations run on
API start and are forward only; there is no supported downgrade path, so snapshot the
metadata volume before upgrading.
