# run.py xwin: a release image plus lld (lld-link) for the Windows cross build
ARG BASE
FROM ${BASE}
RUN dnf install -y --enablerepo=powertools lld ninja-build && dnf clean all   # ninja: Makefiles left most cores idle
