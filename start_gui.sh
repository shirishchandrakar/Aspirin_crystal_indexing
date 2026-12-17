#!/bin/sh
cd "$(dirname "$0")" && exec python3 -m aspirin_indexing.gui "$@"
