FROM node:22-slim

# Set OPENCODE_VERSION to pin a specific release, or leave as "latest"
# and rebuild with --rebuild-harness whenever you want to update.
ARG OPENCODE_VERSION=latest
RUN npm install -g "@opencode/cli@${OPENCODE_VERSION}"

COPY run.sh /opt/nsl/run.sh
COPY sse_proxy.mjs /opt/nsl/sse_proxy.mjs
RUN chmod +x /opt/nsl/run.sh

# Build-context hash label used by ensure_harness_image to detect changes.
ARG NSL_BUILD_CONTEXT_SHA=unknown
LABEL nsl.build-context-sha=$NSL_BUILD_CONTEXT_SHA

WORKDIR /work
ENTRYPOINT []
CMD ["sh", "/opt/nsl/run.sh"]
