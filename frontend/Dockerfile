# Built by deploy/demo.sh. The API address and the Google Maps key end up in the pages, so they are needed at build time.
FROM node:24-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
ARG NEXT_PUBLIC_API_URL
RUN --mount=type=secret,id=web set -a && . /run/secrets/web && set +a && NEXT_OUTPUT=standalone NEXT_TELEMETRY_DISABLED=1 npm run build

FROM node:24-slim
WORKDIR /app
COPY --from=build /app/.next/standalone ./
COPY --from=build /app/.next/static ./.next/static
COPY --from=build /app/public ./public
USER node
ENV HOSTNAME=0.0.0.0 PORT=3000
EXPOSE 3000
CMD ["node", "server.js"]
