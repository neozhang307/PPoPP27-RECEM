#!/bin/sh
# Drops the lines of a cuobjdump -sass listing that depend on the file name (stdin to stdout).
sed -e '/^[[:space:]]*identifier = /d' \
    -e '/\/\/##/d'
