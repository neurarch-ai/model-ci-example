#!/bin/sh
# The chat model this repository serves, pinned to a commit so a redeploy loads exactly
# what was tested. The release gate (.github/workflows/neurarch-gate.yml) checks this line
# on every pull request: the pin, whether the launch starts and fits an L4, and whether the
# chat template renders the same on vLLM as the reference.
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --max-model-len 8192
