import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Configuration
model_name = "pesimachete/cisco-iosxr-telemetry-model_3B"
input_json_file = "generated_responses.json"  # Output from the previous script
output_json_file = "final_cleaned_responses.json"
KEY_PHRASE = "telemetry model-driven"

def clean_and_fix():
    # 1. Load the existing results
    try:
        with open(input_json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Loaded {len(data)} entries from {input_json_file}")
    except FileNotFoundError:
        print(f"Error: Could not find {input_json_file}. Please run the generation script first.")
        return

    # 2. Check if we need to load the model (only if there are items to regenerate)
    #    To be safe, we load it anyway to handle the logic simply.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model {model_name} on {device} for regeneration tasks...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    cleaned_results = []

    # 3. Iterate through data to Clean or Regenerate
    for i, entry in enumerate(data):
        original_prompt = entry.get("original_prompt")
        generated_text = entry.get("generated_response", "")
        
        # --- LOGIC: Check if key phrase exists ---
        if KEY_PHRASE in generated_text:
            # Case A: Good response, needs trimming
            # UPDATED: Use rfind() to find the LAST occurrence of the key phrase
            start_index = generated_text.rfind(KEY_PHRASE)
            cleaned_text = generated_text[start_index:]
            
            entry["generated_response"] = cleaned_text
            entry["status"] = "cleaned"
            print(f"Entry {i+1}: Cleaned successfully (kept last occurrence).")
            
        else:
            # Case B: Bad response, needs regeneration
            print(f"Entry {i+1}: Missing '{KEY_PHRASE}'. Regenerating...")
            
            inputs = tokenizer(original_prompt, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, 
                    max_new_tokens=300,
                    do_sample=True,      # Using sampling to try and get a better result this time
                    temperature=0.4,     # Slightly lower temp to encourage structure
                    pad_token_id=tokenizer.pad_token_id
                )
            
            new_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Check and Clean the NEW text
            if KEY_PHRASE in new_text:
                # UPDATED: Use rfind() here as well for consistency
                start_index = new_text.rfind(KEY_PHRASE)
                cleaned_new_text = new_text[start_index:]
                
                entry["generated_response"] = cleaned_new_text
                entry["status"] = "regenerated_and_cleaned"
                print(f"Entry {i+1}: Regeneration successful (kept last occurrence).")
            else:
                # If it fails again, we save the raw output but mark it as failed
                entry["generated_response"] = new_text
                entry["status"] = "failed_regeneration"
                print(f"Entry {i+1}: Regeneration failed to produce valid config.")

        cleaned_results.append(entry)

    # 4. Save Final Output
    with open(output_json_file, 'w', encoding='utf-8') as f:
        json.dump(cleaned_results, f, indent=4)

    print(f"Processing complete. Saved to {output_json_file}")

if __name__ == "__main__":
    clean_and_fix()