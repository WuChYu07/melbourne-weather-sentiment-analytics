#COMP90024 Team 5 — ChengYuan Wu & student IDs:1733129.
#!/bin/bash
set -e
pip3 install -r requirements.txt -t "${DEPLOY_PKG}"
shopt -s nullglob
for f in *.py; do
  cp -f "$f" "${DEPLOY_PKG}/"
done
if [ -d Test_Fetch ]; then
  cp -rf Test_Fetch "${DEPLOY_PKG}/"
fi
