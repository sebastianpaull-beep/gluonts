#!/usr/bin/env bash
# Run this worktree's pytest suite inside the Doctorate Docker image.
#
# The gluonts fork is baked (non-editable) into the doctorate_m1 image, but the
# Dockerfile deletes its source after pip install, so the worktree tests are NOT
# in the image. We mount the worktree and shadow the baked install with
# PYTHONPATH (src layout), so the branch code is tested against the image's
# baked deps.
#
# No args: full gate, two phases. mxnet is not parallel-safe in this image —
# running -n over the whole suite makes mxnet model accuracy tests fail (they
# pass serially), so:
#   1. everything except test/mx, in parallel (-n4)
#   2. test/mx serially
# With args: run exactly `pytest <args>` once, for narrow/ad-hoc runs.
# Test-only deps (requirements/requirements-test.txt) are pip-installed into the
# throwaway container: flaky, pytest-timeout, pytest-xdist.
#
# ponytail: uses the shared image tag as-is. A branch that adds a *runtime*
# dependency the image lacks needs a rebuild: run Doctorate's
# `scripts/docker.sh --custom --local` first. Ceiling: no auto-rebuild.
set -euo pipefail

FORK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOCTORATE_REPO="${DOCTORATE_REPO:-$HOME/repos/Doctorate/main}"

if [[ ! -f "${DOCTORATE_REPO}/scripts/docker.sh" ]]; then
	echo "test-docker.sh: Doctorate docker.sh not found at ${DOCTORATE_REPO}" >&2
	exit 1
fi

# Resolves DOCKER_LOCAL_IMAGE (shared or worktree marker tag) and CONTAINER_NAME.
# shellcheck source=/dev/null
source "${DOCTORATE_REPO}/scripts/docker.sh"

echo "test-docker.sh: image=${DOCKER_LOCAL_IMAGE} worktree=${FORK_REPO}" >&2

if [[ $# -gt 0 ]]; then
	read -r -d '' REMOTE_CMD <<'EOS' || true
set -e
pip install -q flaky pytest-timeout pytest-xdist
pytest "$@"
EOS
else
	read -r -d '' REMOTE_CMD <<'EOS' || true
set -e
pip install -q flaky pytest-timeout pytest-xdist
echo "=== phase 1: non-mx, parallel ===" >&2
pytest -n4 --doctest-modules --ignore test/nursery --ignore test/mx test
echo "=== phase 2: test/mx, serial ===" >&2
# ponytail: pyproject timeout=60 is too tight for some model accuracy tests in Docker; 180 until we split a faster gate.
pytest --timeout=180 test/mx
EOS
fi

exec docker run --rm \
	-e PYTHONPATH=/work/src \
	-v "${FORK_REPO}":/work \
	-w /work \
	"${DOCKER_LOCAL_IMAGE}" \
	bash -lc "${REMOTE_CMD}" _ "$@"
