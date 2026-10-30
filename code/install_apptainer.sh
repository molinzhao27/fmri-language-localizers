#!/usr/bin/env bash
# One-time install; needs sudo. The Ubuntu PPA package ships the AppArmor profile that lets
# Apptainer use user namespaces (blocked by default on Ubuntu 24.04).
set -euo pipefail
sudo add-apt-repository -y ppa:apptainer/ppa
sudo apt-get update
sudo apt-get install -y apptainer
apptainer --version
