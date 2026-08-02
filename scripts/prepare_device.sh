#!/usr/bin/env bash
set -euo pipefail

# Review the mode ID for your JetPack/device before running.
: "${NVP_MODEL_ID:=2}"

sudo nvpmodel -m "$NVP_MODEL_ID"
sudo jetson_clocks
sudo jetson_clocks --show

