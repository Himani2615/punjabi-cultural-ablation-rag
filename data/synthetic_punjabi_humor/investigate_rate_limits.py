"""
Investigate Gemini API rate limits by inspecting HTTP 429 responses.
"""

import os
import requests
import json
import time


def test_gemini_rate_limits():
    """Test Gemini API to capture rate limit details."""
    print("="*60)
    print("GEMINI RATE LIMIT INVESTIGATION")
    print("="*60)
    
    api_key = os.environ.get('GEMINI_API_KEY')
    if not api_key:
        print("[ERROR] GEMINI_API_KEY not found")
        return
    
    # Test with a simple request to see if we get rate limited
    model_id = "gemini-flash-latest"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key
    }
    
    # Simple test prompt
    payload = {
        "contents": [{
            "parts": [{
                "text": "Say 'hello' in Punjabi"
            }]
        }],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 50
        }
    }
    
    print("\n[TEST] Sending test request...")
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        
        print(f"Status Code: {response.status_code}")
        print(f"Response Headers:")
        for key, value in response.headers.items():
            if 'rate' in key.lower() or 'quota' in key.lower() or 'retry' in key.lower():
                print(f"  {key}: {value}")
        
        if response.status_code == 200:
            print("[OK] Request successful - no rate limit")
            result = response.json()
            if 'usageMetadata' in result:
                usage = result['usageMetadata']
                print(f"Token usage: {usage}")
        elif response.status_code == 429:
            print("[RATE LIMITED] 429 Too Many Requests")
            print(f"Response body:")
            try:
                error_data = response.json()
                print(json.dumps(error_data, indent=2))
                
                # Extract rate limit details
                if 'error' in error_data:
                    error = error_data['error']
                    print(f"\nError details:")
                    print(f"  Message: {error.get('message', 'N/A')}")
                    print(f"  Status: {error.get('status', 'N/A')}")
                    
                    # Check for retry delay
                    if 'details' in error:
                        for detail in error['details']:
                            if 'retryDelay' in detail:
                                print(f"  Retry delay: {detail['retryDelay']}")
                            if 'quotaMetric' in detail:
                                print(f"  Quota metric: {detail['quotaMetric']}")
                            if 'quotaValue' in detail:
                                print(f"  Quota value: {detail['quotaValue']}")
                            if 'quotaLimit' in detail:
                                print(f"  Quota limit: {detail['quotaLimit']}")
            except json.JSONDecodeError:
                print(f"Raw response: {response.text[:500]}")
        else:
            print(f"[ERROR] Unexpected status: {response.status_code}")
            print(f"Response: {response.text[:500]}")
            
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Request failed: {e}")


def test_groq_availability():
    """Test Groq API availability."""
    print("\n" + "="*60)
    print("GROQ API AVAILABILITY TEST")
    print("="*60)
    
    # Check for Groq API key
    groq_key = os.environ.get('GROQ_API_KEY')
    if not groq_key:
        print("[INFO] GROQ_API_KEY not found in environment")
        print("\nTo obtain a Groq API key:")
        print("1. Visit https://console.groq.com/")
        print("2. Sign up for a free account")
        print("3. Navigate to API Keys section")
        print("4. Generate a new API key")
        print("5. Set environment variable: setx GROQ_API_KEY your_key")
        print("\nGroq offers free tier with:")
        print("- 30 requests per minute")
        print("- 14,400 requests per day")
        print("- Access to Llama 3.3 70B and other models")
        return False
    
    print(f"[OK] GROQ_API_KEY found (length: {len(groq_key)})")
    
    # Test Groq API connectivity
    url = "https://api.groq.com/openai/v1/models"
    headers = {
        "Authorization": f"Bearer {groq_key}",
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        models = response.json()
        print("[OK] Connected to Groq API")
        print(f"Available models: {len(models.get('data', []))}")
        
        # Show first few models
        for i, model in enumerate(models.get('data', [])[:5]):
            print(f"  - {model.get('id', 'unknown')}")
        
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Groq API connection failed: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"Response: {e.response.text[:500]}")
        return False


def main():
    """Run all tests."""
    test_gemini_rate_limits()
    test_groq_availability()


if __name__ == "__main__":
    main()
