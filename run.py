# run.py

import torch
import argparse

# Import custom modules
from models import Generator, LATENT_DIM
from data.utils import int_to_char, MAX_LEN

def run_generator(model_path, num_passwords, output_file):
    """Loads a generator and generates passwords."""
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

    # --- 2. Generate Passwords ---
    with torch.no_grad():
        noise = torch.randn(num_passwords, LATENT_DIM).to(device)
        generated_logits = model(noise)
        generated_indices = torch.argmax(generated_logits, dim=2).cpu().tolist()

    passwords = []
    for indices in generated_indices:
        password = ""
        for idx in indices:
            if idx == 0: break
            password += int_to_char.get(idx, '?')
        if password: # Avoid adding empty strings
            passwords.append(password)

    # --- 3. Handle Output ---
    if output_file:
        try:
            with open(output_file, 'w') as f:
                for password in passwords:
                    f.write(password + '\n')
            print(f"✅ Successfully saved {num_passwords} passwords to {output_file}")
        except Exception as e:
            print(f"Error saving to file: {e}")
    else:
        print(f"\n--- {num_passwords} Generated Passwords ---")
        for password in passwords:
            print(password)
        print("-------------------------------")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate passwords using a trained GAN model.")
    parser.add_argument("model_path", type=str, help="Path to the generator .pth file.")
    parser.add_argument("--num", type=int, default=10, help="Number of passwords to generate.")
    parser.add_argument("--output", type=str, help="Optional. File path to save the passwords.")
    args = parser.parse_args()

    run_generator(args.model_path, args.num, args.output)