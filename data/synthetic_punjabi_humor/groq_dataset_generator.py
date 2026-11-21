"""
Full Dataset Expansion using Groq API (Primary) with Gemini fallback.
Generates 3,350+ new records to reach 5,000 total target.
"""

import csv
import json
import os
import random
import time
import requests
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import Counter, defaultdict
import pandas as pd


class GroqDatasetGenerator:
    """Generate diverse Punjabi humour examples using Groq API."""
    
    # Configuration
    MODEL_ID = "qwen/qwen3.8-27b"  # Verified working model
    API_BASE = "https://api.groq.com/openai/v1"
    BATCH_SIZE = 5  # Reduced from 10 to avoid rate limits
    MAX_RETRIES = 5  # Increased retries
    RETRY_DELAY = 10  # Increased delay
    RATE_LIMIT_DELAY = 5  # Increased delay between batches
    
    # Target distribution
    TARGET_TOTAL = 5000
    TARGET_PER_CLASS = 1000
    CLASS_SCRIPT_TARGETS = {
        'gurmukhi': 400,
        'romanized': 350,
        'code_mixed': 250
    }
    
    # Required fields
    REQUIRED_FIELDS = [
        'sample_id', 'text', 'primary_label', 'script_type', 'language',
        'english_translation', 'humour_explanation', 'cultural_reference',
        'cultural_dependency', 'cultural_category', 'offensive_intensity',
        'generation_source', 'validation_status', 'scenario_group_id'
    ]
    
    def __init__(self, api_key: str, output_dir: Path):
        self.api_key = api_key
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load existing dataset
        self.existing_df = self._load_existing_dataset()
        self.existing_records = self.existing_df.to_dict('records') if self.existing_df is not None else []
        
        # Track generated records
        self.generated_records = []
        self.batch_files = []
        self.scenario_counter = 0
        
        # Token usage tracking
        self.total_tokens = 0
        self.total_requests = 0
        
        # Scenario library for diverse generation
        self.scenario_library = self._initialize_scenario_library()
        
        # Calculate gaps
        self.gaps = self._calculate_gaps()
        
    def _load_existing_dataset(self) -> Optional[pd.DataFrame]:
        """Load existing unique dataset."""
        existing_path = self.output_dir / "punjabi_humor_unique.csv"
        if existing_path.exists():
            try:
                df = pd.read_csv(existing_path)
                print(f"[INFO] Loaded {len(df)} existing records")
                return df
            except Exception as e:
                print(f"[WARNING] Could not load existing dataset: {e}")
        return None
    
    def _initialize_scenario_library(self) -> Dict[str, List[str]]:
        """Initialize diverse scenario library for generation."""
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
                "everyday Punjabi expressions and idioms",
                "Punjabi cinema and entertainment",
                "Punjabi music and dance",
                "Punjabi sports and games",
                "Punjabi politics and governance",
                "Punjabi education system",
                "Punjabi healthcare and wellness"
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
                "a reaction to a situation",
                "a comparison or contrast",
                "a rhetorical question",
                "a statement of disbelief",
                "a humorous exaggeration",
                "a cultural observation"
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
                "playful teasing",
                "absurdity",
                "wordplay",
                "cultural clash",
                "generational gap",
                "social awkwardness"
            ]
        }
    
    def _calculate_gaps(self) -> Dict[str, Dict[str, int]]:
        """Calculate gaps between existing and target distribution."""
        gaps = {}
        
        # Since existing records have placeholder translations, we need to generate all 5,000 fresh
        for class_name in ['regular_humor', 'sarcasm', 'dark_humor', 'offensive_humor', 'non_humorous']:
            gaps[class_name] = {}
            
            for script_type in ['gurmukhi', 'romanized', 'code_mixed']:
                target = self.CLASS_SCRIPT_TARGETS[script_type]
                # Generate all records fresh since existing ones have placeholder translations
                gaps[class_name][script_type] = target
        
        return gaps
    
    def _call_groq_api(self, prompt: str, max_tokens: int = 2500) -> Optional[Dict]:
        """Call Groq API with retry logic."""
        url = f"{self.API_BASE}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.MODEL_ID,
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
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"}
        }
        
        for attempt in range(self.MAX_RETRIES):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=60)
                response.raise_for_status()
                
                result = response.json()
                self.total_requests += 1
                
                # Track token usage
                if 'usage' in result:
                    usage = result['usage']
                    self.total_tokens += usage.get('total_tokens', 0)
                
                return result
                
            except requests.exceptions.Timeout:
                print(f"[WARNING] API timeout (attempt {attempt + 1}/{self.MAX_RETRIES})")
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.RETRY_DELAY * (attempt + 1))
                else:
                    return None
                    
            except requests.exceptions.RequestException as e:
                print(f"[ERROR] API request failed (attempt {attempt + 1}/{self.MAX_RETRIES}): {e}")
                if hasattr(e, 'response') and e.response:
                    print(f"Response status: {e.response.status_code}")
                    if e.response.status_code == 429:  # Rate limit
                        print("[INFO] Rate limit hit, waiting 30 seconds...")
                        time.sleep(30)  # Wait longer for rate limit
                    elif e.response.status_code >= 500:  # Server error
                        time.sleep(self.RETRY_DELAY * (attempt + 1))
                    else:
                        return None
                else:
                    if attempt < self.MAX_RETRIES - 1:
                        time.sleep(self.RETRY_DELAY * (attempt + 1))
                    else:
                        return None
        
        return None
    
    def _generate_batch_prompt(self, class_name: str, script_type: str, count: int) -> str:
        """Generate prompt for batch generation."""
        
        script_instructions = {
            'gurmukhi': "Use Gurmukhi Punjabi script (ਪੰਜਾਬੀ)",
            'romanized': "Use Romanized Punjabi (Latin script transliteration)",
            'code_mixed': "Use Punjabi-English code-mixed style (mixing Punjabi and English words)"
        }
        
        class_instructions = {
            'regular_humor': "Generate genuinely funny, lighthearted Punjabi statements",
            'sarcasm': "Generate sarcastic Punjabi statements where intended meaning differs from literal expression",
            'dark_humor': "Generate mild dark humor about difficult situations (keep it appropriate, not offensive)",
            'offensive_humor': "Generate mildly offensive Punjabi teasing (family banter style, not hate speech)",
            'non_humorous': "Generate neutral, non-humorous Punjabi statements about everyday life"
        }
        
        # Sample diverse scenarios
        domains = random.sample(self.scenario_library['domains'], min(5, len(self.scenario_library['domains'])))
        structures = random.sample(self.scenario_library['structures'], min(5, len(self.scenario_library['structures'])))
        mechanisms = random.sample(self.scenario_library['humor_mechanisms'], min(5, len(self.scenario_library['humor_mechanisms'])))
        
        prompt = f"""
Generate exactly {count} diverse Punjabi text examples for the category: {class_name}

Script type: {script_type}
{script_instructions[script_type]}

Class instructions: {class_instructions[class_name]}

Use these diverse domains for inspiration:
{', '.join(domains)}

Use these diverse structures:
{', '.join(structures)}

Use these diverse humor mechanisms:
{', '.join(mechanisms)}

For each example, provide:
- punjabi_text: The Punjabi text (complete sentence or dialogue)
- english_translation: Natural English translation
- explanation: Brief explanation of the humor/meaning
- script_type: One of: gurmukhi, romanized, code_mixed
- primary_label: {class_name}

Format as a JSON array with exactly {count} objects.
Make each example genuinely distinct in scenario, meaning, and linguistic construction.
"""
        
        return prompt
    
    def _parse_and_validate_batch(self, response: Dict, class_name: str, script_type: str) -> List[Dict]:
        """Parse and validate batch response with robust JSON handling."""
        try:
            if 'choices' not in response or len(response['choices']) == 0:
                return []
            
            generated_text = response['choices'][0]['message']['content']
            
            # Try to parse JSON, handling potential truncation
            try:
                examples = json.loads(generated_text)
            except json.JSONDecodeError:
                # Try to extract complete JSON objects from truncated response
                examples = self._extract_complete_json_objects(generated_text)
                if not examples:
                    print(f"[WARNING] Could not parse JSON, skipping batch")
                    return []
            
            valid_records = []
            
            for ex in examples:
                # Normalize field names
                normalized = {
                    'text': ex.get('punjabi_text', ex.get('text', '')),
                    'english_translation': ex.get('english_translation', ex.get('translation', '')),
                    'humour_explanation': ex.get('explanation', ex.get('brief_explanation', '')),
                    'script_type': ex.get('script_type', script_type),
                    'primary_label': ex.get('primary_label', ex.get('label', class_name))
                }
                
                # Validate required fields
                if not all([normalized['text'], normalized['english_translation'], 
                           normalized['humour_explanation'], normalized['script_type'], 
                           normalized['primary_label']]):
                    continue
                
                # Validate script type
                if normalized['script_type'] not in ['gurmukhi', 'romanized', 'code_mixed']:
                    normalized['script_type'] = script_type
                
                # Validate label
                if normalized['primary_label'] not in ['regular_humor', 'sarcasm', 'dark_humor', 
                                                       'offensive_humor', 'non_humorous']:
                    normalized['primary_label'] = class_name
                
                # Create record
                self.scenario_counter += 1
                scenario_id = f"groq_{self.scenario_counter:05d}"
                
                record = {
                    'sample_id': f"{class_name[:3]}_{script_type[:3]}_{scenario_id}",
                    'text': normalized['text'],
                    'primary_label': normalized['primary_label'],
                    'script_type': normalized['script_type'],
                    'language': 'pa' if normalized['script_type'] != 'code_mixed' else 'pa-en',
                    'english_translation': normalized['english_translation'],
                    'humour_explanation': normalized['humour_explanation'],
                    'cultural_reference': 'general',  # Will be refined later
                    'cultural_dependency': 'no',
                    'cultural_category': 'none',
                    'offensive_intensity': 'mild' if class_name == 'offensive_humor' else 'none',
                    'generation_source': 'synthetic_groq',
                    'validation_status': 'machine_generated',
                    'scenario_group_id': scenario_id
                }
                
                valid_records.append(record)
            
            return valid_records
            
        except Exception as e:
            print(f"[ERROR] Batch parsing error: {e}")
            return []
    
    def _extract_complete_json_objects(self, text: str) -> List[Dict]:
        """Extract complete JSON objects from potentially truncated text."""
        import re
        
        # Find all JSON objects in the text
        objects = []
        
        # Pattern to match JSON objects
        pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        matches = re.findall(pattern, text, re.DOTALL)
        
        for match in matches:
            try:
                obj = json.loads(match)
                if isinstance(obj, dict):
                    objects.append(obj)
            except json.JSONDecodeError:
                continue
        
        return objects
    
    def _save_batch(self, records: List[Dict], batch_num: int):
        """Save batch to file."""
        if not records:
            return
        
        batch_file = self.output_dir / f"groq_batch_{batch_num:04d}.csv"
        with open(batch_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.REQUIRED_FIELDS)
            writer.writeheader()
            writer.writerows(records)
        
        self.batch_files.append(batch_file)
        print(f"[SAVED] Batch {batch_num}: {len(records)} records -> {batch_file.name}")
    
    def _load_progress(self):
        """Load existing progress from batch files."""
        existing_batches = list(self.output_dir.glob("groq_batch_*.csv"))
        if existing_batches:
            print(f"[INFO] Found {len(existing_batches)} existing Groq batch files")
            for batch_file in existing_batches:
                try:
                    with open(batch_file, 'r', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        records = list(reader)
                        self.generated_records.extend(records)
                        print(f"  Loaded {len(records)} records from {batch_file.name}")
                except Exception as e:
                    print(f"[WARNING] Could not load {batch_file}: {e}")
    
    def generate_for_class_script(self, class_name: str, script_type: str, target_count: int):
        """Generate records for a specific class/script combination."""
        print(f"\n[GENERATING] {class_name}/{script_type}: target={target_count}")
        
        generated = 0
        batch_num = len(self.batch_files) + 1
        
        while generated < target_count:
            # Calculate how many to generate in this batch
            remaining = target_count - generated
            batch_size = min(self.BATCH_SIZE, remaining)
            
            # Generate prompt
            prompt = self._generate_batch_prompt(class_name, script_type, batch_size)
            
            # Call API
            response = self._call_groq_api(prompt)
            
            if response is None:
                print(f"[ERROR] API call failed, skipping batch")
                break
            
            # Parse and validate
            records = self._parse_and_validate_batch(response, class_name, script_type)
            
            if not records:
                print(f"[WARNING] No valid records in batch, retrying...")
                time.sleep(self.RATE_LIMIT_DELAY)
                continue
            
            # Save batch
            self._save_batch(records, batch_num)
            batch_num += 1
            
            # Update counters
            generated += len(records)
            self.generated_records.extend(records)
            
            print(f"  Generated {generated}/{target_count} records")
            
            # Rate limiting - wait longer between batches
            time.sleep(self.RATE_LIMIT_DELAY * 2)  # Double the delay
        
        print(f"[COMPLETE] {class_name}/{script_type}: {generated} records generated")
        return generated
    
    def generate_full_dataset(self):
        """Generate the full dataset across all classes and scripts."""
        print("="*60)
        print("FULL DATASET GENERATION - GROQ API")
        print("="*60)
        
        # Load existing progress
        self._load_progress()
        
        # Calculate total needed
        total_needed = sum(sum(gaps.values()) for gaps in self.gaps.values())
        print(f"[INFO] Total records needed: {total_needed}")
        print(f"[INFO] Already generated: {len(self.generated_records)}")
        
        # Generate for each class/script combination
        classes = ['regular_humor', 'sarcasm', 'dark_humor', 'offensive_humor', 'non_humorous']
        scripts = ['gurmukhi', 'romanized', 'code_mixed']
        
        for class_name in classes:
            print(f"\n[CLASS] {class_name}")
            for script_type in scripts:
                gap = self.gaps[class_name][script_type]
                if gap > 0:
                    self.generate_for_class_script(class_name, script_type, gap)
                else:
                    print(f"  [SKIP] {class_name}/{script_type}: no gap")
        
        # Save final generated dataset
        self._save_final_dataset()
        
        print("\n" + "="*60)
        print(f"GENERATION COMPLETE")
        print(f"Total generated: {len(self.generated_records)}")
        print(f"Total tokens used: {self.total_tokens}")
        print(f"Total API requests: {self.total_requests}")
        print("="*60)
    
    def _save_final_dataset(self):
        """Save all generated records to final CSV."""
        if not self.generated_records:
            print("[WARNING] No records to save")
            return
        
        final_file = self.output_dir / "punjabi_humor_groq_generated.csv"
        with open(final_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.REQUIRED_FIELDS)
            writer.writeheader()
            writer.writerows(self.generated_records)
        
        print(f"[SAVED] Final dataset: {final_file} ({len(self.generated_records)} records)")
    
    def merge_with_existing(self):
        """Merge generated records with existing dataset."""
        print("\n[Merging with existing dataset...]")
        
        # Load all generated records
        all_generated = []
        for batch_file in self.batch_files:
            try:
                with open(batch_file, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    all_generated.extend(list(reader))
            except Exception as e:
                print(f"[WARNING] Could not load {batch_file}: {e}")
        
        # Combine with existing
        combined = self.existing_records + all_generated
        
        # Save merged dataset
        merged_file = self.output_dir / "punjabi_humor_merged.csv"
        with open(merged_file, 'w', encoding='utf-8', newline='') as f:
            if combined:
                writer = csv.DictWriter(f, fieldnames=self.REQUIRED_FIELDS)
                writer.writeheader()
                writer.writerows(combined)
        
        print(f"[SAVED] Merged dataset: {merged_file} ({len(combined)} records)")
        return merged_file


if __name__ == "__main__":
    # Get API key
    api_key = os.environ.get('GROQ_API_KEY')
    if not api_key:
        print("[ERROR] GROQ_API_KEY environment variable not found")
        print("Please set it using: setx GROQ_API_KEY your_key")
        exit(1)
    
    # Initialize generator
    output_dir = Path(__file__).parent
    generator = GroqDatasetGenerator(api_key, output_dir)
    
    # Generate full dataset
    generator.generate_full_dataset()
    
    # Merge with existing
    generator.merge_with_existing()
