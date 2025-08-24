# evaluate.py

import torch
import argparse
from zxcvbn import zxcvbn # You may need to run: pip install zxcvbn-python

# Import custom modules
from models import Generator, LATENT_DIM
from data.utils import int_to_char, MAX_LEN

def evaluate_model(model_path, num_samples, training_data_path):
    """Loads a generator and evaluates its output quality."""
    print("--- Starting Evaluation ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 1. Load Model ---
    try:
        model = Generator().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"✅ Loaded model: {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # --- 2. Generate Samples ---
    print(f"Generating {num_samples} samples...")
    with torch.no_grad():
        noise = torch.randn(num_samples, LATENT_DIM).to(device)
        generated_logits = model(noise)
        generated_indices = torch.argmax(generated_logits, dim=2).cpu().tolist()

    generated_passwords = []
    for indices in generated_indices:
        password = ""
        for idx in indices:
            if idx == 0: break
            password += int_to_char.get(idx, '?')
        if password: # Avoid adding empty strings
            generated_passwords.append(password)

    if not generated_passwords:
        print("No valid passwords were generated.")
        return

    # --- 3. Calculate Metrics ---
    print("\n--- Evaluation Metrics ---")

    # Uniqueness
    unique_passwords = set(generated_passwords)
    uniqueness_rate = (len(unique_passwords) / len(generated_passwords)) * 100
    print(f"Uniqueness Rate: {uniqueness_rate:.2f}%")

    # Novelty
    print("Checking novelty against training data...")
    try:
        with open(training_data_path, 'r', encoding='utf-8', errors='ignore') as f:
            training_set = set(line.strip() for line in f)
        
        new_passwords = [p for p in unique_passwords if p not in training_set]
        novelty_rate = (len(new_passwords) / len(unique_passwords)) * 100 if unique_passwords else 0
        print(f"Novelty Rate: {novelty_rate:.2f}% (of unique passwords)")
    except FileNotFoundError:
        print(f"Warning: Training data file '{training_data_path}' not found. Skipping novelty check.")

    # Password Strength
    print("Calculating average password strength...")
    total_score = 0
    for password in generated_passwords:
        # zxcvbn returns a score from 0 (terrible) to 4 (very strong)
        total_score += zxcvbn(password)['score']
    
    average_score = total_score / len(generated_passwords)
    print(f"Average Strength Score: {average_score:.2f} (out of 4)")
    print("--------------------------")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a trained GAN Generator.")
    parser.add_argument("model_path", type=str, help="Path to the generator .pth file.")
    parser.add_argument("--num_samples", type=int, default=10000, help="Number of passwords to generate for evaluation.")
    parser.add_argument("--training_data", type=str, default="rockyou.txt", help="Path to the original training data for novelty check.")
    args = parser.parse_args()

    evaluate_model(args.model_path, args.num_samples, args.training_data)