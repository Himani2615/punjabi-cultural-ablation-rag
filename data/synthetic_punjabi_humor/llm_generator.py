"""
LLM-based Punjabi Humour Dataset Generator using Free.ai API
"""

import csv
import json
import random
import time
import requests
from pathlib import Path
from typing import List, Dict, Any
from collections import Counter


class LLMGenerator:
    """Generate diverse Punjabi humour examples using Free.ai API."""
    
    # Free.ai API endpoint (OpenAI-compatible)
    API_URL = "https://api.free.ai/v1/chat/completions"
    
    # Generation targets
    TARGET_PER_CLASS = 1000
    CLASS_SCRIPT_TARGETS = {
        'gurmukhi': 400,
        'romanized': 350,
        'code_mixed': 250
    }
    
    def __init__(self, api_key: str = None, output_dir: Path = None):
        self.api_key = api_key
        self.output_dir = Path(output_dir) if output_dir else Path(__file__).parent
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.generated_records = []
        self.scenario_counter = 0
        
        # Scenario library for diverse generation
        self.scenario_library = self._initialize_scenario_library()
    
    def _initialize_scenario_library(self) -> Dict[str, List[str]]:
        """Initialize diverse scenario library."""
        return {
            'domains': [
                "family relationships and dynamics",
                "college and student life",
                "friendships and social interactions",
                "weddings and social gatherings",
                "village and urban life contrasts",
                "agriculture and farming",
                "food and eating habits",
                "employment and financial struggles",
                "generational differences",
                "everyday social interactions",
                "festivals and traditions",
                "digital communication and social media",
                "marriage and relationships",
                "everyday Punjabi expressions and idioms"
            ],
            'structures': [
                "a dialogue between two people",
                "a one-line observational statement",
                "a question and answer exchange",
                "a situational description with a twist",
                "an ironical statement",
                "an exaggerated observation",
                "a wordplay or pun",
                "a conversational exchange",
                "a short narrative",
                "a reaction to a situation"
            ],
            'humor_mechanisms': [
                "misunderstanding",
                "unexpected punchline",
                "sarcasm",
                "irony",
                "self-deprecating humour",
                "exaggeration",
                "cultural contrast",
                "social observation",
                "dark situational humour",
                "playful teasing"
            ]
        }
    
    def _call_llm(self, prompt: str, max_tokens: int = 200) -> str:
        """Call Free.ai API for generation."""
        if not self.api_key:
            # Fallback: return placeholder if no API key
            return "[API_KEY_REQUIRED] Please set FREE_AI_API_KEY environment variable"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "gpt-4o-mini",  # Use a cost-effective model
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
            "max_tokens": max_tokens,
            "temperature": 0.8
        }
        
        try:
            response = requests.post(self.API_URL, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            return result['choices'][0]['message']['content'].strip()
        except Exception as e:
            print(f"[ERROR] API call failed: {e}")
            return f"[ERROR: {str(e)}]"
    
    def generate_punjabi_text(
        self, 
        class_name: str, 
        script_type: str, 
        domain: str, 
        structure: str,
        humor_mechanism: str
    ) -> Dict[str, Any]:
        """Generate a single Punjabi humour example."""
        
        # Build prompt based on script type
        script_instructions = {
            'gurmukhi': "Write in Gurmukhi Punjabi script (ਪੰਜਾਬੀ).",
            'romanized': "Write in Romanized Punjabi (Latin script transliteration).",
            'code_mixed': "Write in Punjabi-English code-mixed style (mixing Punjabi and English words)."
        }
        
        class_instructions = {
            'regular_humor': "Generate a genuinely funny, lighthearted Punjabi statement.",
            'sarcasm': "Generate a sarcastic Punjabi statement where the intended meaning differs from the literal expression.",
            'dark_humor': "Generate a dark humor Punjabi statement that finds humor in difficult situations (keep it mild, not offensive).",
            'offensive_humor': "Generate a mildly offensive Punjabi teasing statement (family banter style, not hate speech).",
            'non_humorous': "Generate a neutral, non-humorous Punjabi statement about everyday life."
        }
        
        prompt = f"""
Generate ONE short Punjabi text example with the following specifications:

Class: {class_name}
Script: {script_type}
Domain: {domain}
Structure: {structure}
Humor Mechanism: {humor_mechanism}

Instructions:
- {script_instructions[script_type]}
- {class_instructions[class_name]}
- Keep it concise (10-50 characters)
- Make it authentic and natural
- No explanations, just the text

Output ONLY the Punjabi text, nothing else.
"""
        
        text = self._call_llm(prompt, max_tokens=100)
        
        # Generate translation
        translation_prompt = f"""
Translate the following Punjabi text to English. Provide a natural, idiomatic translation that captures the humor and cultural context.

Punjabi text: {text}

Output ONLY the English translation, nothing else.
"""
        translation = self._call_llm(translation_prompt, max_tokens=150)
        
        # Generate explanation
        explanation_prompt = f"""
Explain the humor or meaning of the following Punjabi text in 1-2 sentences.

Punjabi text: {text}
Class: {class_name}

Output ONLY the explanation, nothing else.
"""
        explanation = self._call_llm(explanation_prompt, max_tokens=100)
        
        self.scenario_counter += 1
        scenario_id = f"llm_{self.scenario_counter:05d}"
        
        return {
            'sample_id': f"{class_name[:3]}_{script_type[:3]}_{scenario_id}",
            'text': text,
            'primary_label': class_name,
            'script_type': script_type,
            'language': 'pa' if script_type != 'code_mixed' else 'pa-en',
            'english_translation': translation,
            'humour_explanation': explanation,
            'cultural_reference': domain,
            'cultural_dependency': 'yes' if domain != 'everyday social interactions' else 'no',
            'cultural_category': domain.replace(' ', '_'),
            'offensive_intensity': 'mild' if class_name == 'offensive_humor' else 'none',
            'generation_source': 'llm_generated',
            'validation_status': 'machine_generated',
            'scenario_group_id': scenario_id,
            'generation_domain': domain,
            'generation_structure': structure,
            'generation_mechanism': humor_mechanism
        }
    
    def generate_batch(
        self, 
        class_name: str, 
        script_type: str, 
        target_count: int,
        batch_size: int = 10
    ) -> List[Dict[str, Any]]:
        """Generate a batch of examples for a class/script combination."""
        print(f"[GENERATING] {class_name}/{script_type}: target={target_count}")
        
        records = []
        generated = 0
        
        while generated < target_count:
            # Sample random scenario parameters
            domain = random.choice(self.scenario_library['domains'])
            structure = random.choice(self.scenario_library['structures'])
            mechanism = random.choice(self.scenario_library['humor_mechanisms'])
            
            # Generate example
            example = self.generate_punjabi_text(
                class_name, script_type, domain, structure, mechanism
            )
            
            # Check for errors
            if '[ERROR' in example['text'] or '[API_KEY' in example['text']:
                print(f"[ERROR] Generation failed, skipping")
                time.sleep(1)
                continue
            
            records.append(example)
            generated += 1
            
            if generated % batch_size == 0:
                print(f"  Generated {generated}/{target_count}")
                # Save progress
                self._save_progress()
                # Rate limiting
                time.sleep(1)
        
        self.generated_records.extend(records)
        print(f"[COMPLETE] {class_name}/{script_type}: {len(records)} records")
        
        return records
    
    def _save_progress(self):
        """Save progress to intermediate file."""
        progress_file = self.output_dir / "llm_generation_progress.csv"
        with open(progress_file, 'w', encoding='utf-8', newline='') as f:
            if self.generated_records:
                writer = csv.DictWriter(f, fieldnames=self.generated_records[0].keys())
                writer.writeheader()
                writer.writerows(self.generated_records)
        print(f"[PROGRESS] Saved {len(self.generated_records)} records")
    
    def generate_full_dataset(self):
        """Generate the full dataset across all classes and scripts."""
        print("="*60)
        print("LLM-BASED PUNJABI HUMOUR GENERATION")
        print("="*60)
        
        classes = ['regular_humor', 'sarcasm', 'dark_humor', 'offensive_humor', 'non_humorous']
        scripts = ['gurmukhi', 'romanized', 'code_mixed']
        
        for class_name in classes:
            print(f"\n[CLASS] {class_name}")
            for script_type in scripts:
                target = self.CLASS_SCRIPT_TARGETS[script_type]
                self.generate_batch(class_name, script_type, target)
        
        # Save final dataset
        final_file = self.output_dir / "punjabi_humor_llm_generated.csv"
        with open(final_file, 'w', encoding='utf-8', newline='') as f:
            if self.generated_records:
                writer = csv.DictWriter(f, fieldnames=self.generated_records[0].keys())
                writer.writeheader()
                writer.writerows(self.generated_records)
        
        print("\n" + "="*60)
        print(f"GENERATION COMPLETE: {len(self.generated_records)} records")
        print(f"Saved to: {final_file}")
        print("="*60)
        
        return self.generated_records


if __name__ == "__main__":
    import os
    
    # Check for API key
    api_key = os.environ.get('FREE_AI_API_KEY')
    
    if not api_key:
        print("="*60)
        print("API KEY REQUIRED")
        print("="*60)
        print("To use Free.ai API:")
        print("1. Sign up at https://free.ai/developer/")
        print("2. Get your API key")
        print("3. Set environment variable: set FREE_AI_API_KEY=your_key")
        print("\nAlternatively, modify this script to use another free API:")
        print("- Google AI Studio (no credit card required)")
        print("- Groq (no credit card required)")
        print("- OpenRouter (free models available)")
        print("="*60)
        print("\nProceeding with placeholder mode for testing...")
        print("(No actual generation will occur)")
    else:
        print(f"[INFO] Using Free.ai API")
    
    generator = LLMGenerator(api_key=api_key)
    generator.generate_full_dataset()
