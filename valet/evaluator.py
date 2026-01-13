import re
import json
import difflib
import math
import requests
import os
from typing import Dict, Any, Optional, List, Union

class CiscoEvaluator:
    def __init__(self, llm_endpoint="http://localhost:11434/api/generate", model_name="llama3"):
        self.llm_endpoint = llm_endpoint
        self.model_name = model_name
        # Pre-compile regex patterns
        self.IP_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
        self.PORT_RE = re.compile(r"\b([1-9]\d{0,4})\b")
        self.SENSOR_PATH_RE = re.compile(r"(?i)\b(sensor[-_ ]?path|sensorpath)\b\s*[:=]?\s*(?:\"([^\"]+)\"|'([^']+)'|([^\n\r;]+))")
        
        # Load Semantic Model (Optional - Lazy loaded)
        self.semantic_model = None

    def _get_semantic_model(self):
        if self.semantic_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
            except ImportError:
                print("Warning: sentence-transformers not installed. Semantic score will be 0.")
        return self.semantic_model

    # --- LAYER 1: DETERMINISTIC PARSING ---
    def extract_entities(self, text: str) -> Dict[str, set]:
        """Extracts critical values to form the 'Metadata' for the Judge."""
        ips = set(self.IP_RE.findall(text))
        
        # Filter ports to reasonable range (1024-65535)
        ports = {p for p in self.PORT_RE.findall(text) if 1024 < int(p) < 65535}
        
        # Sensor paths need cleanup (remove quotes/spaces)
        raw_paths = self.SENSOR_PATH_RE.findall(text)
        paths = set()
        for match in raw_paths:
            clean_path = (match[1] or match[2] or match[3]).strip()
            paths.add(clean_path)
            
        return {"ips": ips, "ports": ports, "paths": paths}

    def evaluate_deterministic(self, true_text: str, gen_text: str) -> Dict[str, Any]:
        """Checks if critical entities (IP, Port) are present and correct."""
        true_ents = self.extract_entities(true_text)
        gen_ents = self.extract_entities(gen_text)
        
        score = 1.0
        reasons = []
        critical_fail = False

        # 1. IP Check (Critical - FATAL)
        if not true_ents['ips'].issubset(gen_ents['ips']):
            score = 0.0 
            reasons.append(f"Missing Critical IP: {true_ents['ips'] - gen_ents['ips']}")
            critical_fail = True
        
        # 2. Port Check (Critical - HIGH PENALTY)
        if score > 0 and not true_ents['ports'].issubset(gen_ents['ports']):
            score -= 0.5
            reasons.append(f"Missing Target Port: {true_ents['ports'] - gen_ents['ports']}")
            critical_fail = True

        # 3. Sensor Path Check (Flexible - case insensitive)
        if score > 0:
            true_paths_lower = {p.lower() for p in true_ents['paths']}
            gen_paths_lower = {p.lower() for p in gen_ents['paths']}
            
            if true_paths_lower:
                overlap = len(true_paths_lower & gen_paths_lower)
                path_score = overlap / len(true_paths_lower)
                if path_score < 1.0:
                    deduction = (1.0 - path_score) * 0.2
                    score -= deduction
                    reasons.append(f"Sensor Path mismatch coverage: {int(path_score*100)}%")

        return {
            "score": max(0.0, score),
            "critical_fail": critical_fail,
            "reasons": reasons,
            "metadata": {"ground_truth": true_ents, "candidate": gen_ents}
        }

    # --- LAYER 2: STRUCTURAL & SEMANTIC ---
    def evaluate_structural(self, true_text: str, gen_text: str) -> float:
        """Calculates fuzzy code match ratio."""
        norm_true = "\n".join([l.strip() for l in true_text.splitlines() if l.strip()])
        norm_gen = "\n".join([l.strip() for l in gen_text.splitlines() if l.strip()])
        return difflib.SequenceMatcher(None, norm_true, norm_gen).ratio()

    def evaluate_semantic(self, true_text: str, gen_text: str) -> float:
        """Calculates vector embedding similarity."""
        model = self._get_semantic_model()
        if not model: return 0.0
        
        from sentence_transformers import util
        embeddings = model.encode([true_text, gen_text])
        return util.cos_sim(embeddings[0], embeddings[1])[0][0].item()

    # --- LAYER 3: LLM JUDGE ---
    def evaluate_with_llm(self, prompt: str, true_text: str, gen_text: str, metadata: Dict) -> Dict:
        """Uses 'Pre-Parsed' metadata and 'Rubric' strategies to judge edge cases."""
        
        system_prompt = """You are a Senior Cisco IOS XR Automation Engineer.
        Your goal is to evaluate if a Candidate Configuration is functionally equivalent to the Ground Truth.
        
        RULES:
        1. TRUST THE METADATA: I have already extracted IPs and Ports. If they match in the metadata, do not hallucinate that they are wrong.
        2. IGNORE ORDER: The order of 'sensor-group' or 'destination-group' definitions does not matter in IOS XR.
        3. IGNORE COMMENTS: '!' characters and comments are irrelevant.
        4. FOCUS ON LOGIC: If the command syntax is valid and achieves the user request, it is correct.
        """
        
        evidence_block = f"""
        [AUTOMATED FACT CHECK]
        Ground Truth IPs: {metadata['ground_truth']['ips']}
        Candidate IPs: {metadata['candidate']['ips']}
        (Match Status: {metadata['ground_truth']['ips'] == metadata['candidate']['ips']})
        """

        user_message = f"""
        {evidence_block}

        [User Request]: {prompt}

        [Ground Truth Config]:
        {true_text}

        [Candidate Config]:
        {gen_text}

        Task:
        1. Analyze if the Candidate config performs the same telemetry streaming.
        2. Assign a score from 0 to 10.
        3. Explain WHY.
        
        Output JSON: {{ "score": float, "reasoning": "string" }}
        """

        try:
            payload = {
                "model": self.model_name,
                "prompt": system_prompt + "\n" + user_message,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.0}
            }
            response = requests.post(self.llm_endpoint, json=payload, timeout=30)
            result = json.loads(response.json()['response'])
            return result
        except Exception as e:
            return {"score": 0, "reasoning": f"LLM Call Failed: {str(e)}"}

    # --- MAIN CONTROLLER ---
    def evaluate(self, prompt: str, true_completion: str, generated_completion: str) -> Dict[str, Any]:
        
        # Step 1: Deterministic Check
        det_result = self.evaluate_deterministic(true_completion, generated_completion)
        
        # Calculate these for reporting even if we fail early
        struct_score = self.evaluate_structural(true_completion, generated_completion)
        sem_score = self.evaluate_semantic(true_completion, generated_completion)

        if det_result['critical_fail']:
            return {
                "final_score": det_result['score'] * 10,
                "method": "Deterministic (Hard Fail)",
                "raw_metrics": {
                    "structural": struct_score,
                    "semantic": sem_score,
                    "deterministic": det_result['score']
                },
                "details": det_result['reasons']
            }

        # Step 2: Structural Check
        if struct_score > 0.98:
            return {
                "final_score": 10.0,
                "method": "Structural (Exact Match)",
                "raw_metrics": {
                    "structural": struct_score,
                    "semantic": sem_score,
                    "deterministic": 1.0
                },
                "details": ["Code is structurally identical to ground truth."]
            }

        # Step 3: LLM Judge
        llm_result = self.evaluate_with_llm(
            prompt, 
            true_completion, 
            generated_completion, 
            det_result['metadata']
        )
        
        final_score = llm_result.get('score', 0)
        
        return {
            "final_score": final_score,
            "method": "LLM Judge (Hybrid Refinement)",
            "raw_metrics": {
                "structural": struct_score,
                "semantic": sem_score,
                "llm_score": final_score
            },
            "details": {
                "llm_reasoning": llm_result.get('reasoning'),
                "structural_similarity": f"{struct_score:.2f}",
                "semantic_similarity": f"{sem_score:.2f}",
                "entity_check": "Pass"
            }
        }

# --- BATCH PROCESSING FUNCTION ---
def evaluate_batch_file(
    input_filepath: str, 
    details_output_path: str, 
    summary_output_path: str,
    evaluator: Optional[CiscoEvaluator] = None
):
    """
    Reads a file of JSON objects, evaluates them, and saves details/summary.
    Supports both JSON Array ([{},{}]) and JSONL ({}\n{}) formats.
    """
    if evaluator is None:
        print("Initializing Evaluator...")
        evaluator = CiscoEvaluator()
        
    print(f"Reading batch file: {input_filepath}")
    
    data = []
    try:
        with open(input_filepath, 'r') as f:
            # Try loading as a JSON array first
            try:
                data = json.load(f)
                if not isinstance(data, list):
                     # If it's a single object, wrap it
                    data = [data]
            except json.JSONDecodeError:
                # If that fails, try reading as JSONL (Line Delimited)
                f.seek(0)
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
    except FileNotFoundError:
        print(f"Error: File {input_filepath} not found.")
        return

    print(f"Evaluating {len(data)} items...")
    
    results = []
    
    # Statistics Aggregators
    all_scores = []
    structural_sum = 0
    semantic_sum = 0
    method_counts = {}
    critical_fail_count = 0
    
    for i, item in enumerate(data):
        # Handle variations in key names
        prompt = item.get('original_prompt') or item.get('prompt')
        expected = item.get('expected_completion') or item.get('completion') or item.get('ground_truth')
        generated = item.get('generated_response') or item.get('generated') or item.get('response')
        
        if not (prompt and expected and generated):
            print(f"Skipping Item {i}: Missing required fields (prompt, expected, generated)")
            continue
            
        # Run Evaluation
        eval_result = evaluator.evaluate(prompt, expected, generated)
        
        # Extract metrics
        final_score = eval_result['final_score']
        raw_metrics = eval_result.get('raw_metrics', {})
        
        # Update Aggregates
        all_scores.append(final_score)
        structural_sum += raw_metrics.get('structural', 0)
        semantic_sum += raw_metrics.get('semantic', 0)
        
        method = eval_result['method']
        method_counts[method] = method_counts.get(method, 0) + 1
        
        if method == "Deterministic (Hard Fail)":
            critical_fail_count += 1
            
        # Construct Detailed Output Object
        detailed_entry = {
            "id": i,
            "original_prompt": prompt,
            "evaluation": {
                "final_score": final_score,
                "method": method,
                "details": eval_result['details'],
                "metrics": {
                    "structural_similarity": round(raw_metrics.get('structural', 0), 4),
                    "semantic_similarity": round(raw_metrics.get('semantic', 0), 4)
                }
            },
            # Optional: Include full text if needed for debugging
            # "expected_completion": expected,
            # "generated_response": generated
        }
        results.append(detailed_entry)
        
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(data)}...")

    # Calculate Final Summaries
    total = len(all_scores)
    if total > 0:
        avg_score = sum(all_scores) / total
        avg_struct = structural_sum / total
        avg_sem = semantic_sum / total
        crit_rate = (critical_fail_count / total) * 100
    else:
        avg_score = avg_struct = avg_sem = crit_rate = 0

    summary_report = {
        "dataset_size": total,
        "overall_metrics": {
            "average_score": round(avg_score, 2),
            "average_structural_similarity": round(avg_struct, 4),
            "average_semantic_similarity": round(avg_sem, 4),
            "critical_failure_rate": f"{crit_rate:.1f}%"
        },
        "score_distribution": {
            "perfect (10)": len([s for s in all_scores if s == 10]),
            "good (8-9.9)": len([s for s in all_scores if 8 <= s < 10]),
            "acceptable (5-7.9)": len([s for s in all_scores if 5 <= s < 8]),
            "fail (<5)": len([s for s in all_scores if s < 5])
        },
        "evaluation_methods_used": method_counts
    }

    # Save to files
    print(f"Saving details to {details_output_path}...")
    with open(details_output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Saving summary to {summary_output_path}...")
    with open(summary_output_path, 'w') as f:
        json.dump(summary_report, f, indent=2)

    print("Batch Evaluation Complete.")
    return summary_report

# --- USAGE EXAMPLE ---
if __name__ == "__main__":
    # Create a dummy batch file for demonstration if none exists
    dummy_input = "test_batch_input.json"
    if not os.path.exists(dummy_input):
        dummy_data = [
            {
                "original_prompt": "Configure model-driven telemetry. Sensor: System_Health. Destination: 10.187.253.18 port 38452.",
                "expected_completion": "telemetry model-driven\n sensor-group SYS-HEALTH-STATS\n  sensor-path Cisco-IOS-XR-shellutil-filesystem-oper:file-system/node/file-system-resources\n !\n subscription SUB-SYS-HEALTH\n  sensor-group-id SYS-HEALTH-STATS sample-interval 30000\n  destination-group DG-SYS-HEALTH\n !\n destination-group DG-SYS-HEALTH\n  address-family ipv4 10.187.253.18 port 38452\n   encoding self-describing-gpb\n   protocol grpc tls\n  !\n !\n!",
                "generated_response": "telemetry model-driven\n sensor-group SYS-HEALTH-STATS\n  sensor-path Cisco-IOS-XR-shellutil-filesystem-oper:file-system/node/file-system-resources\n !\n subscription SUB-SYS-HEALTH\n  sensor-group-id SYS-HEALTH-STATS sample-interval 30000\n  destination-group DG-SYS-HEALTH\n !\n destination-group DG-SYS-HEALTH\n  address-family ipv4 10.187.253.18 port 38452\n   encoding self-describing-gpb\n   protocol grpc tls\n  !\n !\n!",
                "status": "cleaned"
            },
            {
                "original_prompt": "Configure model-driven telemetry. Sensor: System_Health. Destination: 10.187.253.18 port 38452.",
                "expected_completion": "telemetry model-driven\n sensor-group SYS-HEALTH-STATS\n  sensor-path Cisco-IOS-XR-shellutil-filesystem-oper:file-system/node/file-system-resources\n !\n destination-group DG-SYS-HEALTH\n  address-family ipv4 10.187.253.18 port 38452\n !",
                "generated_response": "telemetry model-driven\n sensor-group SYS-HEALTH-STATS\n  sensor-path Cisco-IOS-XR-shellutil-filesystem-oper:file-system/node/file-system-resources\n !\n destination-group DG-SYS-HEALTH\n  address-family ipv4 192.168.1.1 port 5555\n !",
                "status": "cleaned"
            }
        ]
        with open(dummy_input, 'w') as f:
            json.dump(dummy_data, f, indent=2)

    # Run the batch evaluator
    evaluator = CiscoEvaluator()
    evaluate_batch_file(
        input_filepath="output_gpt-4_1-mini_base_complete.json",
        details_output_path="evaluation_details_4_1_mini_base.json",
        summary_output_path="evaluation_summary_4_1_mini_base.json",
        evaluator=evaluator
    )
    evaluate_batch_file(
        input_filepath="output_gpt-4_1-mini_strict_complete.json",
        details_output_path="evaluation_details_4_1_mini_strict.json",
        summary_output_path="evaluation_summary_4_1_mini_strict.json",
        evaluator=evaluator
    )
    evaluate_batch_file(
        input_filepath="output_gpt-4_1-nano_base_complete.json",
        details_output_path="evaluation_details_4_1_mini_nano.json",
        summary_output_path="evaluation_summary_4_1_mini_nano.json",
        evaluator=evaluator
    )
    evaluate_batch_file(
        input_filepath="output_gpt-4_1-nano_strict_complete.json",
        details_output_path="evaluation_details_4_1_nano_strict.json",
        summary_output_path="evaluation_summary_4_1_nano_strict.json",
        evaluator=evaluator
    )