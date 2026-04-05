from datasets import Dataset

class LogicDataProcessor:
    """
    Handles the transformation of raw data into the specific conversational format 
    required by modern Reinforcement Learning algorithms.
    """
    def __init__(self):
        # The system prompt forces the model into our desired "thinking" structure
        self.system_prompt = (
            "You are a strict, logical reasoning assistant. "
            "You must think step-by-step, and you MUST wrap your final answer "
            "in <answer> and </answer> tags. Only provide the final numeric answer inside the tags."
        )

    def format_for_rl(self, example):
        """
        Converts a single raw dictionary into a Chat Template prompt.
        The GRPOTrainer specifically looks for the 'prompt' column.
        """
        chat_format = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": example["question"]}
        ]
        
        # Extract the final number from GSM8K's answer format (e.g., ".... #### 42")
        gold_answer_full = str(example["answer"])
        gold_value = gold_answer_full.split("####")[-1].strip()
        
        return {
            "prompt": chat_format,
            # We keep the gold answer so our RewardSystem can use it later
            "gold_answers": gold_value 
        }

    def prepare_dataset(self, raw_data):
        """Applies the format to a Hugging Face Dataset."""
        print("🔧 Processing raw dataset...")
        # Check if it's already a Dataset, otherwise convert
        if isinstance(raw_data, list):
            dataset = Dataset.from_list(raw_data)
        else:
            dataset = raw_data
        # Apply the formatting function to every row
        return dataset.map(self.format_for_rl)
