# Building a GRPO Pipeline on Apple Silicon: From OOMs to Gradients!

Creating a robust Reinformcent Learning (RL) pipeline from scratch isn't just about tweaking learning rates; it’s a battle against Out-Of-Memory (OOM) exceptions, `NaN` gradient crashes, and zero-variance math bugs. 

In this walkthrough, we will cover the entire architectural shift from a dummy 4-question script to a full `gsm8k` SFT-compatible RL training loop running perfectly on an M4 Mac.

## 1. Upgrading to GSM8K and the Sparse Reward Problem

Our original script relied on a simple string exact match for `<answer>True</answer>`. But to scale this, we integrated HuggingFace's `gsm8k` dataset. 

> [!WARNING]
> **The Problem:** The `gsm8k` answers are formatted with reasoning steps followed by a hash separator (e.g., `... reasoning ... #### 42`). A direct match causes the model to fail formatting checks on 100% of generations, causing `Reward Standard Deviation = 0.0`. In GRPO geometry, dividing advantage by 0 variance halts training gradients immediately! 

To fix this, we created a **multi-tiered partial reward system**.
```diff
-    def exact_match_reward(self, completions, gold_answers, **kwargs):
-        # Exact match logic only
-        ...
-        if not match: rewards.append(-0.5)

+    def format_reward_func(self, completions, **kwargs):
+        # Partial Structural Points
+        return [1.0 if match else (0.5 if "<answer>" else 0.0)]
+
+    def logic_reward_func(self, completions, gold_answers, **kwargs):
+        # Large Math Points!
+        if match and extracted_answer == gold_str: reward = 2.0
+        elif gold_str in content: reward = 0.5 
```

## 2. Surviving Apple Silicon's 20GB Bound (The OOM Crash)

When running GRPO, the trainer generates parallel sequences (controlled by `num_generations`). 

Asking a model to generate 4 parallel completions up to `256` tokens simultaneously triggers an exponential Attention mechanism spike that completely crashed the M4 Unified Memory allocation.

> [!TIP]
> **The Fix:** Because math logic questions and answers in `gsm8k` are naturally short, we sliced the maximum attention boundary precisely in half!

```diff
         training_args = GRPOConfig(
-            num_generations=4, 
-            max_prompt_length=256,
-            max_completion_length=256,
+            num_generations=4, 
+            max_prompt_length=128,
+            max_completion_length=128,
```

## 3. The Dreaded 'NaN' MPS Sampling Bug

Even after dodging memory cliffs, the pyTorch `multinomial` sampling engine would violently crash with `RuntimeError: probability tensor contains either inf, nan or element < 0` exactly at step 6.

Why? **Gradient Explosions**. During RL algorithms, reward variations cause extremely violent gradients. Because we originally tried saving memory using standard `torch.float16`, the mathematical limit of the float matrix was breached, creating `infinite` weights and NaN generators. 

We locked the pipeline entirely to `bfloat16`, combining the memory savings of a 16-bit float with the massive numerical explosion ceiling of an FP32 matrix!

```diff
-        self.model = AutoModelForCausalLM.from_pretrained(
-            "Qwen/Qwen2.5-0.5B-Instruct",
-            torch_dtype=torch.float16, 
-        )

+        self.model = AutoModelForCausalLM.from_pretrained(
+            "HuggingFaceTB/SmolLM2-360M-Instruct",
+            torch_dtype=torch.bfloat16, 
+        )
```

By safely migrating to the tightly integrated `SmolLM2-360M-Instruct`, we created the ultimate lightweight logic engine. The model is now capable of pulling `grad_norms` around `2.5` while utilizing full hardware MPS acceleration, taking an ETA of just ~2 hours for a full 500-question epoch scale!
