# The published image with this branch's Python checked out over its own copy.
# Nothing is rebuilt: every fix on the branch must stay Python only.
#   docker build --network host --build-arg COMMIT=<sha> \
#     -t atom-qwen4-fixes:<short sha> - < docker/qwen4_fixes.dockerfile
# The base is the image built from 82bfd21cc, where the branch starts.
FROM rocm/atom-dev@sha256:617a52cc825376ddf5722dc38d920b56ead4412e56dffeb8f41df08add80b70f
ARG COMMIT
RUN test -n "$COMMIT" && cd /app/ATOM \
 && git -c safe.directory='*' fetch -q https://github.com/jgong5/ATOM.git "$COMMIT" \
 && git -c safe.directory='*' checkout -q --detach "$COMMIT" \
 && test -z "$(git -c safe.directory='*' status --porcelain)"
LABEL atom.commit=$COMMIT
