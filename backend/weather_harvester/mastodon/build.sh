#!/bin/sh
# Melbourne sentiment analytics (my part of a group project).
pip3 install -r ${SRC_PKG}/requirements.txt -t ${SRC_PKG} && cp -r ${SRC_PKG} ${DEPLOY_PKG}
