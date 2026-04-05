import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOTrainer, GRPOConfig

class ReasoningRLTrainer:
    """
    The core Engine. Handles model loading, hyperparameter configuration, 
    and the actual GRPO training loop.
    """
    def __init__(self, model_name="HuggingFaceTB/SmolLM2-360M-Instruct"):
        print(f"Loading model and tokenizer: {model_name}")
        
        # Load the tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Ensure there is a pad token for batching
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Load the LLM 
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16, # bfloat16 prevents infinite gradient overflows common in RL
            device_map="auto" # Automatically places the model on the GPU if available
        )

    def train(self, dataset, reward_functions, output_dir="./mini-r1-model"):
        """Configures and starts the training process."""
        print("Configuring GRPO Trainer...")
        
        # These are the SFT magic numbers for GRPO
        training_args = GRPOConfig(
            output_dir=output_dir,
            learning_rate=1e-5,
            num_train_epochs=3,
            # We keep generations at 4 to prevent NaN advantages (variance=0), but lower lengths to prevent OOM
            num_generations=4, 
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            max_prompt_length=128,
            max_completion_length=128,
            logging_steps=1,
            save_steps=100,
        )

        # Initialize the trainer
        trainer = GRPOTrainer(
            model=self.model,
            processing_class=self.tokenizer,
            reward_funcs=reward_functions, # Passing our multiple logic checkers!
            args=training_args,
            train_dataset=dataset,
        )

        print("Starting the RL Training Loop. Waiting for the Aha! moment...")
        trainer.train()
        
        print(f"Training complete. Model saved to {output_dir}")
        trainer.save_model(output_dir)
