#!/bin/bash
cd ~/workspace/github-tools/guia-freellmapi-redz/freellmapi
set -a; . ./.env; set +a
exec npm run start -w server
