#!/bin/bash
# ChengYuan Wu — COMP90024 individual extract (student ID 1733129).
set -e
pip3 install -r requirements.txt -t "${DEPLOY_PKG}"
shopt -s nullglob
for f in *.py; do
  cp -f "$f" "${DEPLOY_PKG}/"
done
if [ -d Test_Fetch ]; then
  cp -rf Test_Fetch "${DEPLOY_PKG}/"
fi
