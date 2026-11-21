"""
Minimal Gemini API connectivity test with 5 Punjabi examples.
"""

import os
import requests
import json
from pathlib import Path


def main():
    """Run minimal API test."""
    print("="*60)
    print("MINIMAL GEMINI API TEST")
    print("="*60)
    
    # Check API key
    api_key = os.environ.get('GEMINI_API_KEY')
    if not api_key:
        print("[ERROR] GEMINI_API_KEY not found")
        return
    
    print(f"[OK] API key accessible (length: {len(api_key)})")
    
    # Test connectivity with short timeout
    print("\n[TEST] Connectivity check...")
    api_url = "https://generativelanguage.googleapis.com/v1beta/models"
    headers = {"x-goog-api-key": api_key}
    
    try:
        response = requests.get(api_url, headers=headers, timeout=30)
        response.raise_for_status()
        print("[OK] Connected to Gemini API")
        
        models = response.json()
        if 'models' in models:
            print(f"[INFO] Available models: {len(models['models'])}")
            # Show first few models
            for i, model in enumerate(models['models'][:5]):
                print(f"  - {model.get('displayName', 'unknown')}")
    except requests.exceptions.Timeout:
        print("[ERROR] Connection timed out after 30 seconds")
        return
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Connection failed: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"Response: {e.response.text[:200]}")
        return
    
    # Generate 5 examples with structured JSON output
    print("\n[TEST] Generating 5 Punjabi examples with structured JSON...")
    
    # Use gemini-flash-latest with structured JSON output
    model_id = "gemini-flash-latest"
    gen_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    
    prompt = """
Generate exactly 5 diverse Punjabi text examples, one for each of these categories:
1. regular_humor (funny, lighthearted)
2. sarcasm (ironic, opposite meaning)
3. dark_humor (mild dark humor about difficult situations)
4. offensive_humor (mild teasing/banter, not hate speech)
5. non_humorous (neutral statement)

For each example, provide:
- The Punjabi text (use Gurmukhi script for some, Romanized Punjabi for others, and code-mixed for variety)
- English translation
- Brief explanation
- Script type (gurmukhi, romanized, or code_mixed)
- Primary label (one of: regular_humor, sarcasm, dark_humor, offensive_humor, non_humorous)

Make each example a complete sentence or dialogue, not a fragment. Use culturally authentic and diverse scenarios.
"""
    
    payload = {
        "contents": [{
            "parts": [{
                "text": prompt
            }]
        }],
        "generationConfig": {
            "temperature": 0.9,
            "maxOutputTokens": 2500,
            "responseMimeType": "application/json"
        }
    }
    
    gen_headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key
    }
    
    try:
        response = requests.post(gen_url, headers=gen_headers, json=payload, timeout=60)
        response.raise_for_status()
        
        result = response.json()
        print("[OK] Generation successful")
        
        # Extract usage
        if 'usageMetadata' in result:
            usage = result['usageMetadata']
            print(f"\n[USAGE]")
            print(f"  Prompt tokens: {usage.get('promptTokenCount', 'N/A')}")
            print(f"  Completion tokens: {usage.get('candidatesTokenCount', 'N/A')}")
            print(f"  Total tokens: {usage.get('totalTokenCount', 'N/A')}")
        
        # Extract generated text
        if 'candidates' in result and len(result['candidates']) > 0:
            generated_text = result['candidates'][0]['content']['parts'][0]['text']
            print(f"\n[GENERATED OUTPUT]")
            print(generated_text)
            
            # Parse JSON
            try:
                examples = json.loads(generated_text)
                print(f"\n[VALIDATION]")
                print(f"  Parsed JSON successfully")
                print(f"  Number of examples: {len(examples)}")
                
                # Validate structure - handle both field name variations
                required_fields = ['label', 'text', 'translation', 'explanation', 'script_type']
                # Also accept alternative field names
                alt_fields = {
                    'label': ['primary_label', 'label'],
                    'text': ['punjabi_text', 'text'],
                    'translation': ['english_translation', 'translation'],
                    'explanation': ['explanation', 'brief_explanation'],
                    'script_type': ['script_type']
                }
                valid_labels = ['regular_humor', 'sarcasm', 'dark_humor', 'offensive_humor', 'non_humorous']
                valid_scripts = ['gurmukhi', 'romanized', 'code_mixed']
                
                all_valid = True
                labels_seen = set()
                
                for i, ex in enumerate(examples):
                    print(f"\nExample {i+1}:")
                    
                    # Normalize field names
                    normalized = {}
                    for field in required_fields:
                        for alt in alt_fields.get(field, [field]):
                            if alt in ex and ex[alt]:
                                normalized[field] = ex[alt]
                                break
                    
                    # Check required fields
                    missing = [f for f in required_fields if f not in normalized]
                    if missing:
                        print(f"  [ERROR] Missing fields: {missing}")
                        all_valid = False
                        continue
                    
                    # Check for empty fields
                    empty_fields = [f for f in required_fields if not normalized.get(f, '').strip()]
                    if empty_fields:
                        print(f"  [ERROR] Empty fields: {empty_fields}")
                        all_valid = False
                        continue
                    
                    # Check label validity
                    label = normalized.get('label', '')
                    if label not in valid_labels:
                        print(f"  [ERROR] Invalid label: {label}")
                        all_valid = False
                    else:
                        labels_seen.add(label)
                    
                    # Check script validity
                    script = normalized.get('script_type', '')
                    if script not in valid_scripts:
                        print(f"  [ERROR] Invalid script_type: {script}")
                        all_valid = False
                    
                    print(f"  Label: {label}")
                    print(f"  Script: {script}")
                    print(f"  Text: {normalized.get('text', 'N/A')}")
                    print(f"  Translation: {normalized.get('translation', 'N/A')}")
                    print(f"  Explanation: {normalized.get('explanation', 'N/A')}")
                
                # Check all labels represented
                if len(labels_seen) != 5:
                    print(f"\n[ERROR] Not all labels represented. Found: {labels_seen}")
                    all_valid = False
                
                if all_valid:
                    print(f"\n[OK] All validation checks passed")
                    
                    # Save to file
                    output_file = Path(__file__).parent / "gemini_test_examples.json"
                    with open(output_file, 'w', encoding='utf-8') as f:
                        json.dump(examples, f, indent=2, ensure_ascii=False)
                    print(f"[OK] Saved to: {output_file}")
                else:
                    print(f"\n[WARNING] Some validation checks failed")
                
            except json.JSONDecodeError as e:
                print(f"[ERROR] JSON parse error: {e}")
                print(f"Raw output: {generated_text[:500]}")
        
        print("\n" + "="*60)
        print("TEST COMPLETE")
        print("="*60)
        
    except requests.exceptions.Timeout:
        print("[ERROR] Generation timed out after 60 seconds")
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Generation failed: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"Response status: {e.response.status_code}")
            print(f"Response: {e.response.text[:500]}")


if __name__ == "__main__":
    main()
