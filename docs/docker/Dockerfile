# Static image of the built docs (docs.carlanomaly.de), published to
# ghcr.io/carlanomaly/devkit-docs by .github/workflows/docs.yml.
#
# Build context is docs/, after `sphinx-build -b html docs docs/_build/html`
# (docs/.dockerignore limits the context to the HTML and the nginx config):
#   docker build -f docs/docker/Dockerfile -t devkit-docs docs
#   docker run --rm -p 8080:8080 devkit-docs
#
# Serves plain HTTP on 8080 as a non-root user; TLS is the host's reverse proxy's job.
# The floating 1.31-alpine tag picks up nginx/alpine patch releases: the weekly scheduled
# run rebuilds it, and Dependabot proposes moves to newer nginx lines.
FROM nginxinc/nginx-unprivileged:1.31-alpine

COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
# Outside the base image's /usr/share/nginx/html, so its welcome page can never be served
# in place of a missing docs page.
COPY _build/html/ /srv/docs/

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD wget -q -O /dev/null http://127.0.0.1:8080/healthz || exit 1
