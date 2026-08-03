#!/bin/sh
# ChengYuan Wu — COMP90024 individual extract (student ID 1733129).
pip3 install -r ${SRC_PKG}/requirements.txt -t ${SRC_PKG} && cp -r ${SRC_PKG} ${DEPLOY_PKG}
