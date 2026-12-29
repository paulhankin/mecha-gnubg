#!/bin/sh
# Builds the fastest command line gnubg for AMD Zen 4 processors (Ryzen 7000,
# EPYC 9004...), in the current directory: AVX-512, link time optimization,
# and a profile from games that gnubg plays against itself.
#
# usage: ./build-znver4.sh [other options for configure]
#
# The result does not start on processors without AVX-512. For another one that
# has it, set ARCH, for instance ARCH=native.
set -e

ARCH=${ARCH:-znver4}
JOBS=${JOBS:-$(nproc)}
FLAGS="-O3 -march=$ARCH -mprefer-vector-width=256 -flto=auto"
PROFILE="$(pwd)/profile-data"

build() {
    make clean
    make -j"$JOBS" CFLAGS="$FLAGS $1"
}

[ -x configure ] || ./autogen.sh
./configure --without-gtk --without-board3d --enable-simd=avx512 \
    AR=gcc-ar RANLIB=gcc-ranlib NM=gcc-nm CFLAGS="$FLAGS" "$@"

rm -rf "$PROFILE"
build "-fprofile-generate -fprofile-update=atomic -fprofile-dir=$PROFILE"

for seed in 1 2 3; do
    ./gnubg -t -q -r --pkgdatadir="$(pwd)" --datadir="$(pwd)" <<EOT
set rng mersenne
set seed $seed
set threads 1
set automatic game on
set automatic roll on
set player 0 gnubg
set player 1 gnubg
set player 0 chequerplay evaluation plies 1
set player 0 cubedecision evaluation plies 2
set player 1 chequerplay evaluation plies 2
set player 1 cubedecision evaluation plies 2
new match 3
quit
y
EOT
done

build "-fprofile-use -fprofile-dir=$PROFILE -fprofile-partial-training -Wno-missing-profile"
