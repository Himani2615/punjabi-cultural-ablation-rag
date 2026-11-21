"""
Test Google Gemini API connectivity and generation capability.
"""

import os
import requests
import json


def test_api_key():
    """Test if GEMINI_API_KEY environment variable is accessible."""
    api_key = os.environ.get('GEMINI_API_KEY')
    
    if api_key:
        if api_key and len(api_key) > 10:
            print("[OK] GEMINI_API_KEY environment variable is accessible")
            print(f"[INFO] Key length: {len(api_key)} characters")
            print(f"[INFO] Key prefix: {api_key[:8]}...")
            return True
        else:
            print("[ERROR] GEMINI_API_KEY exists but appears invalid (too short)")
            return False
    else:
        print("[ERROR] GEMINI_API_KEY environment variable not found")
        return False


def test_gemini_connectivity(api_key: str):
    """Test connectivity to Google Gemini API."""
    print("\n" + "="*60)
    print("TESTING GEMINI API CONNECTIVITY")
    print("="*60)
    
    # Google Gemini API endpoint
    api_url = "https://generativelanguage.googleapis.com/v1beta/models"
    
    headers = {
        "x-goog-api-key": api_key
    }
    
    try:
        response = requests.get(api_url, headers=headers, timeout=10)
        response.raise_for_status()
        
        models = response.json()
        
        print("[OK] Successfully connected to Google Gemini API")
        print(f"\nAvailable models:")
        
        # List available models
        if 'models' in models:
            for model in models['models']:
                model_name = model.get('name', 'unknown')
                display_name = model.get('displayName', 'unknown')
                print(f"  - {display_name} ({model_name})")
        
        return True, models
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Failed to connect to Gemini API: {e}")
        return False, None


def test_generation(api_key: str, model_name: str = "models/gemini-2.5-flash-lite"):
    """Test generation with a small request for 5 diverse Punjabi examples."""
    print("\n" + "="*60)
    print("TESTING GENERATION - 5 PUNJABI EXAMPLES")
    print("="*60)
    
    # Remove 'models/' prefix if present for the URL
    model_id = model_name.replace("models/", "")
    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key
    }
    
    # Test prompt for 5 diverse Punjabi examples across all labels and scripts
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
- Label (one of: regular_humor, sarcasm, dark_humor, offensive_humor, non_humorous)

Format as a JSON array with fields: label, text, translation, explanation, script_type

Make the examples culturally authentic and diverse. Use different scenarios for each.
"""
    
    payload = {
        "contents": [{
            "parts": [{
                "text": prompt
            }]
        }],
        "generationConfig": {
            "temperature": 0.9,
            "maxOutputTokens": 1000
        }
    }
    
    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        
        result = response.json()
        
        print("[OK] Generation request successful")
        
        # Extract usage information
        usage = None
        if 'usageMetadata' in result:
            usage = result['usageMetadata']
            print(f"\n[USAGE]")
            print(f"  Prompt tokens: {usage.get('promptTokenCount', 'N/A')}")
            print(f"  Completion tokens: {usage.get('candidatesTokenCount', 'N/A')}")
            print(f"  Total tokens: {usage.get('totalTokenCount', 'N/A')}")
        
        # Extract generated text
        if 'candidates' in result and len(result['candidates']) > 0:
            generated_text = result['candidates'][0]['content']['parts'][0]['text']
            print(f"\n[GENERATED TEXT]")
            print(generated_text)
            
            # Try to parse as JSON
            try:
                # Clean up the text to extract JSON
                json_start = generated_text.find('[')
                json_end = generated_text.rfind(']') + 1
                if json_start != -1 and json_end > json_start:
                    json_str = generated_text[json_start:json_end]
                    examples = json.loads(json_str)
                    print(f"\n[VALIDATION]")
                    print(f"  Successfully parsed JSON")
                    print(f"  Number of examples: {len(examples)}")
                    
                    # Check for required fields
                    required_fields = ['label', 'text', 'translation', 'explanation', 'script_type']
                    for i, ex in enumerate(examples):
                        missing = [f for f in required_fields if f not in ex]
                        if missing:
                            print(f"  Example {i}: Missing fields {missing}")
                        else:
                            print(f"  Example {i}: All fields present")
                            print(f"    Label: {ex.get('label', 'N/A')}")
                            print(f"    Script: {ex.get('script_type', 'N/A')}")
                            print(f"    Text preview: {ex.get('text', 'N/A')[:50]}...")
                    
                    return True, examples, usage
                else:
                    print(f"[WARNING] Could not find JSON array in response")
                    return True, generated_text, usage
            except json.JSONDecodeError as e:
                print(f"[WARNING] Could not parse as JSON: {e}")
                return True, generated_text, usage
        
        return True, result, usage
        
    except requests.exceptions.Timeout:
        print(f"[ERROR] Generation request timed out after 60 seconds")
        return False, None, None
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Generation request failed: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"Response status: {e.response.status_code}")
            print(f"Response: {e.response.text[:500]}")
        return False, None, None


def main():
    """Run all tests."""
    print("="*60)
    print("GEMINI API TEST SUITE")
    print("="*60)
    
    # Test 1: Environment variable
    print("\n[TEST 1] Environment Variable Check")
    print("-"*60)
    has_key = test_api_key()
    
    if not has_key:
        print("\n[ABORT] Cannot proceed without API key")
        return
    
    api_key = os.environ.get('GEMINI_API_KEY')
    
    # Test 2: Connectivity
    print("\n[TEST 2] API Connectivity")
    print("-"*60)
    connected, models = test_gemini_connectivity(api_key)
    
    if not connected:
        print("\n[ABORT] Cannot connect to API")
        return
    
    # Test 3: Generation
    print("\n[TEST 3] Generation Test - 5 Punjabi Examples")
    print("-"*60)
    
    # Use a free-tier model
    test_model = "models/gemini-2.5-flash-lite"
    success, result, usage = test_generation(api_key, test_model)
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Environment variable: {'OK' if has_key else 'FAIL'}")
    print(f"API connectivity: {'OK' if connected else 'FAIL'}")
    print(f"Generation: {'OK' if success else 'FAIL'}")
    
    if success and usage:
        print(f"\nToken usage for test:")
        print(f"  Total: {usage.get('totalTokenCount', 'N/A')}")
        print(f"\nEstimated quota for 5,000 records:")
        # Rough estimate: test used ~500 tokens for 5 examples
        # 5,000 records would need ~500,000 tokens
        print(f"  Estimated: ~500,000 tokens")
        print(f"  Note: Free tier typically provides 15-60 requests per minute")
        print(f"  Note: Free tier typically provides 1M+ tokens per day")
    
    print("\n" + "="*60)
    print("TEST COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
