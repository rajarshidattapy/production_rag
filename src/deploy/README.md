# Deployment

`enable-vector.sql` initializes pgvector in the shared PostgreSQL service.
The shared `Dockerfile` and `docker-compose.yml` support Docker and Podman.
`podman-compose.override.yml` configures the rootless Podman user mapping.
Follow the [local deployment guide](../../docs/deploy.md#local-compose) from
the repository root.

The Compose file uses the repository root as its build context so the image can
include `src`, `scripts`, `requirements.txt`, `setup.py`, and `index.html`.
Its bind mounts therefore point two levels up to the root-level `data` and
optional `secrets` directories.

Both builders read `.dockerignore` from the repository root, which keeps `.env`
and `secrets/` out of the build context.
