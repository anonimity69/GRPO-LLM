from datasets import load_dataset
from data_processing import LogicDataProcessor
from rewards import RewardSystem
from trainer import ReasoningRLTrainer

def main():
    # 1. Load GSM8K dataset
    print("Downloading math dataset...")
    # Grabs 500 questions
    raw_dataset = load_dataset("gsm8k", "main", split="train[:500]") 

    # 2. Instantiate our OOP Components
    data_processor = LogicDataProcessor()
    reward_system = RewardSystem()
    rl_trainer = ReasoningRLTrainer()

    # 3. Run the Pipeline
    # Format the data
    ready_dataset = data_processor.prepare_dataset(raw_dataset)
    
    # Start the training! (Pass the multiple reward methods)
    rl_trainer.train(
        dataset=ready_dataset,
        reward_functions=[
            reward_system.format_reward_func, 
            reward_system.logic_reward_func
        ]
    )

if __name__ == "__main__":
    main()
