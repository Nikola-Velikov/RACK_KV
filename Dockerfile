FROM node:24-alpine AS builder

WORKDIR /app/website

COPY website/package*.json ./
RUN npm ci

COPY website/ ./
COPY benchmarks/data/evidence.json /app/benchmarks/data/evidence.json

RUN npm run build

FROM nginx:alpine

COPY --from=builder /app/website/out /usr/share/nginx/html

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]