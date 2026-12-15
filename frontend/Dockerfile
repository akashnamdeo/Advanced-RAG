# Frontend: static chat UI on nginx.
#   docker build -t advanced-rag-frontend ./frontend
# BACKEND_URL decides who handles /api/*:
#   set  (docker compose)  -> nginx proxies /api/* to it
#   empty (behind an ALB)  -> the ALB routes /api/* to the backend target group
FROM nginx:1.27-alpine

ENV BACKEND_URL="" \
    NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1

COPY default.conf.template /etc/nginx/templates/default.conf.template
COPY index.html styles.css app.js /usr/share/nginx/html/
EXPOSE 80

HEALTHCHECK --interval=30s --timeout=3s CMD wget -qO- http://localhost/healthz >/dev/null || exit 1
