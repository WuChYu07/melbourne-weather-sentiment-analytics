#!/bin/bash
#Melbourne sentiment analytics (my part of a group project).
# This is the build script for the weather data serialization.
# Fission Python builder: runs in unpacked source dir; ${DEPLOY_PKG} is the staging dir for the function.
set -e
pip3 install -r requirements.txt -t "${DEPLOY_PKG}"
shopt -s nullglob
for f in *.py; do
  cp -f "$f" "${DEPLOY_PKG}/"
done
cp -f schema_v4.json "${DEPLOY_PKG}/"
