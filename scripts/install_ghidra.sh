#!/usr/bin/env bash
# Download the pinned Ghidra release into ~/tools (no sudo). Ghidra 12.2 needs JDK 25.
set -euo pipefail
VERSION="12.2"
ZIP="ghidra_12.2_PUBLIC_20261016.zip"
URL="https://github.com/NationalSecurityAgency/ghidra/releases/download/Ghidra_${VERSION}_build/${ZIP}"
DEST="${HOME}/tools"
if [ -n "${GHIDRA_HOME:-}" ] && [ -x "${GHIDRA_HOME}/support/analyzeHeadless" ]; then
  echo "Ghidra found at ${GHIDRA_HOME}"; exit 0
fi
if [ -x "${DEST}/ghidra_${VERSION}_PUBLIC/support/analyzeHeadless" ]; then
  echo "Ghidra found at ${DEST}/ghidra_${VERSION}_PUBLIC"; exit 0
fi
mkdir -p "${DEST}"
wget -q "${URL}" -O "${DEST}/${ZIP}"
unzip -q "${DEST}/${ZIP}" -d "${DEST}"
rm -f "${DEST}/${ZIP}"
echo "Installed Ghidra ${VERSION} to ${DEST}/ghidra_${VERSION}_PUBLIC"
