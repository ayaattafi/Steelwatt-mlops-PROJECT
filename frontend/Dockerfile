# Image du front : fichiers statiques servis par Nginx, /api/ relayé vers l'API.
# docker build -t steelwatt-front frontend
FROM nginxinc/nginx-unprivileged:1.27-alpine

# Seule la variable API_UPSTREAM est remplacée dans le gabarit (pas $uri, $host...).
ENV API_UPSTREAM=http://nginx:80 \
    NGINX_ENVSUBST_FILTER=API_UPSTREAM

COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY index.html style.css *.csv /usr/share/nginx/html/
COPY js /usr/share/nginx/html/js
COPY assets /usr/share/nginx/html/assets

USER 101
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:8080/"]
