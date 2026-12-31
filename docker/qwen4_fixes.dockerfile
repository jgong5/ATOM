# The published image with this branch's atom/ copied over its own.
# Nothing is rebuilt: every fix on the branch must stay Python only.
#   git archive HEAD | docker build -f docker/qwen4_fixes.dockerfile \
#     --build-arg COMMIT=$(git rev-parse HEAD) -t atom-qwen4-fixes:$(git rev-parse --short=9 HEAD) -
# The base is the image built from 82bfd21cc, where the branch starts.
FROM rocm/atom-dev@sha256:617a52cc825376ddf5722dc38d920b56ead4412e56dffeb8f41df08add80b70f
ARG COMMIT
LABEL atom.commit=$COMMIT
COPY atom /app/ATOM/atom
