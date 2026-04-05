import torch
import random
from transformers import AutoModelForCausalLM, AutoTokenizer

def run_tests():
    print("Loading the tuned Reasoning Model...")
    model_path = "./mini-r1-model"
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16, 
        device_map="auto"
    )

    # Encode the </answer> token sequence so we can use it as a stop signal
    stop_str = "</answer>"
    stop_ids = tokenizer.encode(stop_str, add_special_tokens=False)

    # System prompt tuned for word problems
    system_prompt = (
        "You are a math assistant. "
        "Show your working briefly, then give your final numeric answer inside <answer></answer> tags. "
        "Do not write anything after the closing </answer> tag."
    )

    # Hand-crafted word problems — a mix of easy, medium, and tricky
    test_cases = [
        # Easy addition/subtraction
        "Sarah has 8 apples. She gives 3 to her friend. How many apples does Sarah have now?",
        "Tom has 5 marbles and finds 7 more. How many marbles does Tom have?",
        "A jar has 12 cookies. If you eat 4, how many are left?",
        # Shopping / money
        "A pencil costs $2 and a notebook costs $5. How much do they cost together?",
        "You have $20 and buy a toy for $13. How much change do you get?",
        # Groups / multiplication
        "There are 4 bags with 3 oranges in each bag. How many oranges are there in total?",
        "A classroom has 5 rows of desks with 6 desks in each row. How many desks are there?",
        # Multi-step
        "Lisa has 10 stickers. She buys 5 more and then gives away 3. How many stickers does she have?",
        "Mike earns $8 per hour. He works for 3 hours. How much does he earn?",
        "A farm has 7 cows and 5 chickens. How many legs do all the animals have in total?",
        # Division
        "You have 15 candies and want to share them equally among 3 friends. How many does each friend get?",
        "A pizza has 8 slices. If 2 people share it equally, how many slices does each person get?",
        # Slightly harder
        "A train travels 60 miles in 1 hour. How far does it go in 3 hours?",
        "Ben is 12 years old. His sister is half his age. How old is his sister?",
        "A store sells shirts for $10 each. If you buy 3 shirts, how much do you pay?",
    ]

    with open("log.txt", "w") as log_file:
        def log_print(text):
            print(text, flush=True)
            log_file.write(str(text) + "\n")

        for i, question in enumerate(test_cases, 1):
            log_print(f"\n{'='*60}")
            log_print(f"Test Case {i}/{len(test_cases)}: {question}")
            log_print(f"{'='*60}")
            
            # THREE-SHOT with word-problem style examples (closer to GSM8K training data)
            prompt = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "John has 5 apples and buys 3 more. How many apples does he have?"},
                {"role": "assistant", "content": "John starts with 5 apples. He buys 3 more. 5 + 3 = 8.\n<answer>8</answer>"},
                {"role": "user", "content": "A box has 12 balls. You remove 4. How many balls are left?"},
                {"role": "assistant", "content": "The box starts with 12 balls. We remove 4. 12 - 4 = 8.\n<answer>8</answer>"},
                {"role": "user", "content": question}
            ]
            
            inputs = tokenizer.apply_chat_template(
                prompt, 
                return_tensors="pt", 
                add_generation_prompt=True, 
                return_dict=True
            ).to(model.device)
            
            # Stop at </answer> to prevent hallucination
            outputs = model.generate(
                **inputs, 
                max_new_tokens=128,
                do_sample=False,
                eos_token_id=stop_ids[-1]
            )
            
            # Decode only the new tokens
            input_length = inputs['input_ids'].shape[1]
            generated_tokens = outputs[0][input_length:]
            response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            log_print(f"\n--- Model Response ---")
            log_print(response.strip())

if __name__ == "__main__":
    run_tests()
