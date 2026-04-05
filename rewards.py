import re

class RewardSystem:
    """
    This replaces the "Physics Engine" (like CartPole) in standard RL.
    It reads the LLM's text output and calculates a numeric reward based on accuracy.
    """
    def __init__(self):
        # We compile the Regex pattern once for efficiency
        self.answer_pattern = re.compile(r'<answer>(.*?)</answer>', re.DOTALL)

    def _extract_content(self, completion):
        """Helper to extract text from HuggingFace's chat format dicts."""
        if isinstance(completion, list) and len(completion) > 0 and isinstance(completion[0], dict) and 'content' in completion[0]:
            return completion[0]['content']
        elif isinstance(completion, dict) and 'content' in completion:
            return completion['content']
        return str(completion)
        
    def format_reward_func(self, completions, **kwargs):
        """Reward strictly for having <answer> tags. This provides crucial early gradients."""
        return [
            1.0 if self.answer_pattern.search(self._extract_content(c)) else 
            (0.5 if "<answer>" in self._extract_content(c) else 0.0) 
            for c in completions
        ]

    def logic_reward_func(self, completions, gold_answers, **kwargs):
        """Reward actually getting the correct answer."""
        rewards = []
        
        for completion, gold in zip(completions, gold_answers):
            content = self._extract_content(completion)
            match = self.answer_pattern.search(content)
            gold_str = str(gold).strip()
            
            if match:
                # 2. Verify the logic inside the answer tags
                extracted_answer = match.group(1).strip()
                if extracted_answer == gold_str:
                    rewards.append(2.0) # Big reward for mathematical exactness!
                else:
                    rewards.append(0.0) # Wrong math
            else:
                # 3. Fallback partial credit: Model didn't use tags correctly, 
                # but did they at least guess the right number somewhere in the text?
                if gold_str in content:
                    rewards.append(0.5)
                else:
                    rewards.append(0.0)
                
        return rewards
