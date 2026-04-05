# Debugging and Scaling the GRPO Training Pipeline

This document outlines the architectural plans, debugging strategies, and optimizations we employed to stabilize a Reinforcement Learning reasoning pipeline (GRPO) on Apple Silicon (M4).

## Goal Description
The objective was to take a baseline RL reasoning script, adapt it to a large-scale mathematics dataset (`gsm8k`), and optimize it to run without Out-Of-Memory (OOM) crashes or numerical instabilities on Apple Silicon MPS.

## Proposed Changes and Technical Fixes

### 1. Data Processing and Dataset Integration
- **Objective**: Transition from 4 hardcoded dictionaries to 500 questions from `gsm8k`.
- **Implementation**: 
  - Utilize `datasets.load_dataset` to stream data.
  - Modify `LogicDataProcessor.format_for_rl` to correctly strip out the answer rationale (`#### 42`) to feed solely the integer answer as the `gold_answers` expectation.

### 2. Overcoming the Sparse Reward Problem (NaN Issue #1)
- **Objective**: Ensure the model receives gradient flow from the beginning, instead of stalling at a flat `-0.5` negative reward sequence.
- **Implementation**: Split the reward system into multiple granular functions.
  - `format_reward_func`: Rewards `0.5` points for the use of `<answer>` tags, to teach structural obedience early.
  - `logic_reward_func`: Rewards a massive `2.0` points if the number matched, and `0.5` points if the number was found outside of correctly formatted tags. 
  - Having multiple partial credits ensures the GRPO advantage fraction `(reward - mean) / std` avoids dividing by a standard deviation of 0.

### 3. Slaying the "Out-Of-Memory" Beast
- **Objective**: Train a 360M parameter model on a 20GB Apple Silicon Unified Memory without triggering `RuntimeError: MPS backend out of memory`.
- **Implementation**:
  - Dramatically reduce sequence allocations by lowering both `max_prompt_length` and `max_completion_length` to `128` (since GSM8k problems are short).
  - This cuts the `O(N^2)` attention memory overhead exponentially.

### 4. Bypassing PyTorch MPS Multinomial Bugs
- **Objective**: Stop the pipeline from crashing with `RuntimeError: probability tensor contains either inf, nan or element < 0` during generation.
- **Implementation**: 
  - Traced the bug back to `float16` gradient accumulation causing massive overflows during the reward backpropagation.
  - Reverted to explicit `torch.bfloat16` mapping, which shares the massive exponent ceiling of `float32`, completely protecting RL gradient spikes from blowing up weights to `inf`/`NaN`.
  - Migrated natively to `HuggingFaceTB/SmolLM2-360M-Instruct`, which processes flawlessly on the M-Series chip without edge-case sampling bugs.

### Final Pipeline Architecture
* **Dataset**: `gsm8k` (split: `train[:500]`, Epochs: `3`)
* **Base Model**: `SmolLM2-360M-Instruct`
* **Precision**: `torch.bfloat16`
* **Hyperparameters**: `num_generations=4`, `per_device_train_batch_size=1`, `max_length=128`.
