import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Configuration
model_name = "pesimachete/cisco-iosxr-telemetry-model_3B"
input_file = "judge_dataset.jsonl"
output_file = "generated_responses.json"

# Toggle this to True to prepend the System Prompt to the input prompts
USE_AUGMENTED_PROMPT = True 

SYSTEM_PROMPT = """You are a Cisco IOS XR network engineer generating IOS XR 7.x model-driven telemetry configuration.

INPUTS:
- USER_REQUEST: describes the intent (e.g., “BGP telemetry”), destination IP/port, and optionally interval.
- CONTEXT: a list of valid YANG sensor-path candidates.

HARD RULES:
- Output ONLY IOS XR configuration lines (no explanations, no comments, no markdown).
- Use ONLY IOS XR 7.x telemetry model-driven syntax.
- NEVER use these commands/tokens anywhere: stream, transport, destination-ip, destination-port, "no tls".
- Use protocol line exactly: "protocol grpc no-tls".
- Sensor paths: ONLY output sensor-path values that appear verbatim in CONTEXT. Do not invent paths.
- Put ALL sensor-path lines inside a sensor-group.
- Put ALL destination settings inside a destination-group exactly as shown.
- Subscription MUST use "destination-group-id DG-GRPC" (not "destination-group DG-GRPC").

DEFAULTS:
- If interval not provided, use sample-interval 30000 (milliseconds).
- If sensor-group/subscription names not provided, create meaningful uppercase names (e.g., BGP-STATS, SUB-BGP).

OUTPUT FORMAT (exact structure, order, and indentation; adapt names/values):
telemetry model-driven
 sensor-group <SENSOR_GROUP_NAME>
  sensor-path <PATH_1>
  sensor-path <PATH_2>
 !
 destination-group DG-GRPC
  address-family ipv4
   destination <DEST_IP>
    port <DEST_PORT>
    encoding self-describing-gpb
    protocol grpc no-tls
 !
 subscription <SUBSCRIPTION_NAME>
  sensor-group-id <SENSOR_GROUP_NAME> sample-interval <INTERVAL_MS>
  destination-group-id DG-GRPC
 !
"""

def generate_responses():
    # 1. Check for GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 2. Load the model and tokenizer
    print(f"Loading model: {model_name}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        
        # Set pad_token_id to eos_token_id if not set (common issue with some models)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
            
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    results = []

    # 3. Read the input dataset
    print(f"Reading prompts from {input_file}...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: The file {input_file} was not found.")
        return

    # 4. Generate responses
    print(f"Starting generation for {len(lines)} prompts...")
    print(f"Prompt Augmentation: {'ENABLED' if USE_AUGMENTED_PROMPT else 'DISABLED'}")
    
    for i, line in enumerate(lines):
        try:
            data = json.loads(line)
            prompt = data.get("prompt")
            
            if not prompt:
                continue

            print(f"Generating {i+1}/{len(lines)}...")

            # Apply System Prompt if enabled
            if USE_AUGMENTED_PROMPT:
                final_input_text = f"{SYSTEM_PROMPT}\n{prompt}"
            else:
                final_input_text = prompt

            # Tokenize input
            inputs = tokenizer(final_input_text, return_tensors="pt").to(device)

            # Generate output
            # max_new_tokens controls the length of the generated response
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, 
                    max_new_tokens=200,  # Adjust based on expected config length
                    do_sample=True,      # Set to False for deterministic output
                    temperature=0.7,     # Controls randomness (lower = more deterministic)
                    pad_token_id=tokenizer.pad_token_id
                )

            # Decode output
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract just the newly generated part (optional, depending on need)
            # This logic assumes the model repeats the prompt or continues directly.
            # If you want pure completion, you might slice generated_text[len(prompt):]
            
            result_entry = {
                "original_prompt": prompt,
                "augmented": USE_AUGMENTED_PROMPT,
                "full_input_used": final_input_text,
                "expected_completion": data.get("completion", ""), # Preserving original completion for comparison
                "generated_response": generated_text
            }
            results.append(result_entry)

        except json.JSONDecodeError:
            print(f"Skipping line {i+1}: Invalid JSON format")
            continue
        except Exception as e:
            print(f"Error processing prompt {i+1}: {e}")
            continue

    # 5. Save to JSON file
    print(f"Saving results to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)

    print("Done!")

if __name__ == "__main__":
    generate_responses()