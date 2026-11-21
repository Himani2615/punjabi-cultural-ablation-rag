"""
Test Groq API connectivity and model availability.
"""

import os
import requests
import json


def test_groq_connectivity():
    """Test Groq API connectivity and list available models."""
    print("="*60)
    print("GROQ API CONNECTIVITY TEST")
    print("="*60)
    
    api_key = os.environ.get('GROQ_API_KEY')
    if not api_key:
        print("[ERROR] GROQ_API_KEY environment variable not found")
        print("Please set it using: setx GROQ_API_KEY your_key")
        return False
    
    print(f"[OK] GROQ_API_KEY found (length: {len(api_key)})")
    
    # Test connectivity
    url = "https://api.groq.com/openai/v1/models"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        models = response.json()
        print("[OK] Connected to Groq API")
        print(f"Available models: {len(models.get('data', []))}")
        
        # Show all models
        print("\nAll available models:")
        for model in models.get('data', []):
            print(f"  - {model.get('id', 'unknown')}")
        
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Groq API connection failed: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"Response status: {e.response.status_code}")
            print(f"Response: {e.response.text[:500]}")
        return False


def test_groq_generation(api_key: str, model_id: str = "qwen/qwen3.8-27b"):
    """Test Groq generation with structured JSON output."""
    print("\n" + "="*60)
    print("GROQ GENERATION TEST")
    print("="*60)
    
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # Test prompt for 5 Punjabi examples
    prompt = """
Generate exactly 5 diverse Punjabi text examples, one for each of these categories:
1. regular_humor (funny, lighthearted)
2. sarcasm (ironic, opposite meaning)
3. dark_humor (mild dark humor about difficult situations)
4. offensive_humor (mild teasing/banter, not hate speech)
5. non_humorous (neutral statement)

For each example, provide:
- punjabi_text: The Punjabi text (use Gurmukhi script for some, Romanized Punjabi for others, and code-mixed for variety)
- english_translation: Natural English translation
- explanation: Brief explanation of the humor/meaning
- script_type: One of: gurmukhi, romanized, code_mixed
- primary_label: One of: regular_humor, sarcasm, dark_humor, offensive_humor, non_humorous

Format as a JSON array with exactly 5 objects.
Make each example a complete sentence or dialogue, not a fragment.
"""
    
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": "You are an expert in Punjabi language and culture. Generate authentic, natural Punjabi text."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.9,
        "max_tokens": 2000,
        "response_format": {"type": "json_object"}
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        
        result = response.json()
        print("[OK] Generation successful")
        
        # Extract usage
        if 'usage' in result:
            usage = result['usage']
            print(f"\n[USAGE]")
            print(f"  Prompt tokens: {usage.get('prompt_tokens', 'N/A')}")
            print(f"  Completion tokens: {usage.get('completion_tokens', 'N/A')}")
            print(f"  Total tokens: {usage.get('total_tokens', 'N/A')}")
        
        # Extract generated text
        if 'choices' in result and len(result['choices']) > 0:
            generated_text = result['choices'][0]['message']['content']
            print(f"\n[GENERATED OUTPUT]")
            print(generated_text)
            
            # Try to parse JSON
            try:
                examples = json.loads(generated_text)
                print(f"\n[VALIDATION]")
                print(f"  Parsed JSON successfully")
                print(f"  Number of examples: {len(examples)}")
                
                # Validate structure
                required_fields = ['punjabi_text', 'english_translation', 'explanation', 'script_type', 'primary_label']
                valid_labels = ['regular_humor', 'sarcasm', 'dark_humor', 'offensive_humor', 'non_humorous']
                valid_scripts = ['gurmukhi', 'romanized', 'code_mixed']
                
                all_valid = True
                labels_seen = set()
                
                for i, ex in enumerate(examples):
                    print(f"\nExample {i+1}:")
                    
                    # Check required fields
                    missing = [f for f in required_fields if f not in ex]
                    if missing:
                        print(f"  [ERROR] Missing fields: {missing}")
                        all_valid = False
                        continue
                    
                    # Check for empty fields
                    empty_fields = [f for f in required_fields if not ex.get(f, '').strip()]
                    if empty_fields:
                        print(f"  [ERROR] Empty fields: {empty_fields}")
                        all_valid = False
                        continue
                    
                    # Check label validity
                    label = ex.get('primary_label', '')
                    if label not in valid_labels:
                        print(f"  [ERROR] Invalid label: {label}")
                        all_valid = False
                    else:
                        labels_seen.add(label)
                    
                    # Check script validity
                    script = ex.get('script_type', '')
                    if script not in valid_scripts:
                        print(f"  [ERROR] Invalid script_type: {script}")
                        all_valid = False
                    
                    print(f"  Label: {label}")
                    print(f"  Script: {script}")
                    print(f"  Text: {ex.get('punjabi_text', 'N/A')[:50]}...")
                    print(f"  Translation: {ex.get('english_translation', 'N/A')[:50]}...")
                
                # Check all labels represented
                if len(labels_seen) != 5:
                    print(f"\n[ERROR] Not all labels represented. Found: {labels_seen}")
                    all_valid = False
                
                if all_valid:
                    print(f"\n[OK] All validation checks passed")
                    return True, examples, usage
                else:
                    print(f"\n[WARNING] Some validation checks failed")
                    return False, examples, usage
                    
            except json.JSONDecodeError as e:
                print(f"[ERROR] JSON parse error: {e}")
                print(f"Raw output: {generated_text[:500]}")
                return False, generated_text, usage
        
        return False, None, None
        
    except requests.exceptions.Timeout:
        print("[ERROR] Generation timed out after 60 seconds")
        return False, None, None
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Generation failed: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"Response status: {e.response.status_code}")
            print(f"Response: {e.response.text[:500]}")
        return False, None, None


def main():
    """Run all tests."""
    # Test connectivity
    connected = test_groq_connectivity()
    
    if not connected:
        print("\n[ABORT] Cannot connect to Groq API")
        return
    
    # Test generation
    api_key = os.environ.get('GROQ_API_KEY')
    success, result, usage = test_groq_generation(api_key)
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Connectivity: {'OK' if connected else 'FAIL'}")
    print(f"Generation: {'OK' if success else 'FAIL'}")
    
    if success and usage:
        print(f"\nToken usage:")
        print(f"  Total: {usage.get('total_tokens', 'N/A')}")
        print(f"\nEstimated quota for 3,350 records:")
        # Rough estimate: test used ~2000 tokens for 5 examples
        # 3,350 records would need ~1,340,000 tokens
        print(f"  Estimated: ~1,340,000 tokens")
        print(f"  Note: Groq free tier provides 14,400 requests/day")
        print(f"  Note: Groq free tier provides ~500K tokens/day")
    
    print("\n" + "="*60)
    print("TEST COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
