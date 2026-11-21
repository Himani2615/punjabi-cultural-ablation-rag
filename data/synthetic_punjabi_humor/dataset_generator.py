"""
Synthetic Punjabi Humour Dataset Generator
Template-based generation with resumable batch processing.
"""

import csv
import json
import random
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
import hashlib


class PunjabiHumorGenerator:
    """Template-based generator for Punjabi humour dataset."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.master_file = self.output_dir / "punjabi_humor_master.csv"
        self.metadata_file = self.output_dir / "generation_metadata.json"
        self.batch_dir = self.output_dir / "batches"
        self.batch_dir.mkdir(exist_ok=True)
        
        # Load existing progress
        self.generated_records = []
        self.scenario_counter = 0
        self._load_progress()
        
        # Templates organized by class and script type
        self.templates = self._initialize_templates()
        
        # Cultural references from knowledge bases
        self.cultural_refs = self._load_cultural_references()
    
    def _load_progress(self):
        """Load previously generated records for resumability."""
        if self.master_file.exists():
            with open(self.master_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                self.generated_records = list(reader)
                if self.generated_records:
                    max_id = max(int(r.get('sample_id', '0').replace('s', '')) 
                               for r in self.generated_records)
                    self.scenario_counter = max_id
            print(f"[INFO] Loaded {len(self.generated_records)} existing records")
    
    def _load_cultural_references(self) -> Dict[str, List[str]]:
        """Load cultural references from knowledge bases."""
        refs = {
            'punjabi': [],
            'indian': [],
            'western': []
        }
        
        kb_dir = Path(__file__).parent.parent.parent / "cultural_knowledge"
        
        for corpus, filename in [('punjabi', 'punjabi_context.txt'),
                                 ('indian', 'indian_context.txt'),
                                 ('western', 'western_context.txt')]:
            file_path = kb_dir / filename
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # Extract concepts and cultural context
                    entries = content.split('---')
                    for entry in entries:
                        if '[CONCEPT]:' in entry:
                            concept_match = entry.split('[CONCEPT]:')[1].split('\n')[0].strip()
                            if concept_match and concept_match != "Unspecified Concept":
                                refs[corpus].append(concept_match)
        
        print(f"[INFO] Loaded cultural references: punjabi={len(refs['punjabi'])}, "
              f"indian={len(refs['indian'])}, western={len(refs['western'])}")
        return refs
    
    def _initialize_templates(self) -> Dict[str, Dict[str, List[Dict]]]:
        """Initialize generation templates for each class and script type."""
        
        templates = {
            'regular_humor': {
                'gurmukhi': [
                    {
                        'template': 'ਜਦੋਂ {person} ਨੇ {action} ਕੀਤਾ, ਤਾਂ {reaction} ਹੋ ਗਿਆ।',
                        'vars': {
                            'person': ['ਮੇਰੇ ਪਿਤਾ ਜੀ', 'ਮੇਰੀ ਮਾਂ', 'ਮੇਰਾ ਭਰਾ', 'ਮੇਰੀ ਭੈਣ', 'ਮੇਰਾ ਦੋਸਤ', 'ਪਿੰਡ ਦਾ ਸਰਪੰਚ', 'ਮੇਰਾ ਚਾਚਾ', 'ਮੇਰੀ ਤਾਈ'],
                            'action': ['ਖਾਣਾ ਬਣਾਇਆ', 'ਗੱਡੀ ਚਲਾਈ', 'ਫੋਨ ਕੀਤਾ', 'ਗੀਤ ਗਾਇਆ', 'ਮਜ਼ਾਕ ਕੀਤਾ', 'ਕੰਮ ਕੀਤਾ', 'ਗੱਲ ਕੀਤੀ'],
                            'reaction': ['ਸਾਰੇ ਹੱਸ ਪਏ', 'ਘਰ ਵਿੱਚ ਹੰਗਾਮਾ ਹੋ ਗਿਆ', 'ਕਿਸੇ ਨੂੰ ਵਿਸ਼ਵਾਸ ਨਹੀਂ ਹੋਇਆ', 'ਸਭ ਕੁਝ ਠੀਕ ਹੋ ਗਿਆ', 'ਕੋਈ ਨਹੀਂ ਸਮਝਿਆ']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{person} ਨੂੰ {food} ਇੰਨੀ ਪਸੰਦ ਹੈ ਕਿ {exaggeration}।',
                        'vars': {
                            'person': ['ਮੇਰੇ ਚਾਚਾ', 'ਮੇਰੀ ਤਾਈ', 'ਮੇਰਾ ਭਾਣਜਾ', 'ਪਿੰਡ ਦਾ ਕਾਕਾ', 'ਮੇਰਾ ਦਾਦਾ', 'ਮੇਰੀ ਦਾਦੀ'],
                            'food': ['ਮੱਕੀ ਦੀ ਰੋਟੀ', 'ਸਰ੍ਸੋਂ ਦਾ ਪਰਾਉਂਠਾ', 'ਪੰਨੀਰ', 'ਛੋਲੇ', 'ਗੁਲਗਲੇ', 'ਲੱਸੀ', 'ਕੜ੍ਹੀ'],
                            'exaggeration': ['ਰੋਜ਼ ਸਵੇਰੇ ਸੁਪਨੇ ਵਿੱਚ ਵੀ ਆਉਂਦਾ ਹੈ', 'ਘਰ ਵਿੱਚ ਸਟਾਕ ਬਣਾ ਲਿਆ ਹੈ', 'ਬਿਨਾਂ ਖਾਧੇ ਸੌ ਜਾਂਦਾ ਹੈ', 'ਸੌ ਵਾਰ ਖਾ ਸਕਦਾ ਹੈ']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_food'
                    },
                    {
                        'template': 'ਵਿਆਹ ਵਿੱਚ {situation} ਤਾਂ {punchline}।',
                        'vars': {
                            'situation': ['ਬਾਰਾਤ ਦੀ ਰਸਮ', 'ਵਰਮਾਲਾ', 'ਸ਼ਗਨ', 'ਫੇਰੇ', 'ਸ਼ਾਦੀ'],
                            'punchline': ['ਸਾਰੇ ਮੋਬਾਈਲ ਚੁੱਕ ਕੇ ਬੈਠੇ ਰਹੇ', 'ਦੂਰਦਰਸ਼ਨ ਦੇਖਣ ਲੱਗ ਪਏ', 'ਕੋਈ ਕੰਮ ਨਹੀਂ ਹੋਇਆ', 'ਸਭ ਕੁਝ ਉਲਟ ਪੁਲਟ ਹੋ ਗਿਆ', 'ਸਭ ਥੱਕ ਗਏ']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_wedding'
                    },
                    {
                        'template': '{place} ਵਿੱਚ {event} ਹੋਣ ਤਾਂ {outcome}।',
                        'vars': {
                            'place': ['ਪਿੰਡ', 'ਸ਼ਹਿਰ', 'ਕਾਲਜ', 'ਦਫ਼ਤਰ', '�ਰ'],
                            'event': ['ਮੀਟਿੰਗ', 'ਪਾਰਟੀ', 'ਸਮਾਰੋਹ', 'ਤਿਉਹਾਰ'],
                            'outcome': ['ਸਭ ਦੇਰ ਹੋ ਗਏ', 'ਕੁਝ ਵੀ ਨਹੀਂ ਹੋਇਆ', 'ਸਭ ਖੁਸ਼ ਰਹੇ', 'ਮਜ਼ਾਕ ਹੋ ਗਿਆ']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{person} ਦਾ {possession} {description} ਹੈ।',
                        'vars': {
                            'person': ['ਮੇਰਾ', 'ਤੇਰਾ', 'ਉਸਦਾ', 'ਸਾਡਾ'],
                            'possession': ['ਘਰ', 'ਗੱਡੀ', 'ਫੋਨ', 'ਕੰਮ'],
                            'description': ['ਬਹੁਤ ਵਧੀਆ', 'ਬਹੁਤ ਪੁਰਾਣਾ', 'ਬਹੁਤ ਨਵਾਂ', 'ਬਹੁਤ ਵੱਡਾ']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': 'ਖੇਤ ਵਿੱਚ {activity} ਕਰਦੇ ਸਮੇ {observation}।',
                        'vars': {
                            'activity': ['ਕੰਮ', 'ਖੇਡੀ', 'ਸਿੰਚਾਈ'],
                            'observation': ['ਸੂਰਜ ਬਹੁਤ ਤੇਜ਼ ਸੀ', 'ਹਵਾ ਚੱਲ ਰਹੀ ਸੀ', 'ਬਾਰਿਸ਼ ਆਈ', 'ਮੌਸਮ ਸੁਹਾਵਣਾ ਸੀ']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_rural'
                    }
                ],
                'romanized': [
                    {
                        'template': 'Jadon {person} ne {action} kita, ta {reaction} ho gaya.',
                        'vars': {
                            'person': ['mere papa', 'meri maa', 'mera bhai', 'meri behen', 'mera dost', 'pind da sarpanch', 'mere chacha', 'meri tayi'],
                            'action': ['khana banaya', 'gaddi chalayi', 'phone kita', 'geet gaya', 'mazaak kita', 'kam kita', 'gal kiti'],
                            'reaction': ['sade has paye', 'ghar vich hangama ho gaya', 'kise nu vishwas nahi hoya', 'sab kuch theek ho gaya', 'koi nahi samjha']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{person} nu {food} itni pasand hai ki {exaggeration}.',
                        'vars': {
                            'person': ['mere chacha', 'meri tayi', 'mera bhanja', 'pind da kaka', 'mera dada', 'meri dadi'],
                            'food': ['makki di roti', 'sarson da parontha', 'paneer', 'chole', 'gulgule', 'lassi', 'kadi'],
                            'exaggeration': ['roz subah sapne vich aunda hai', 'ghar vich stock bana liya hai', 'bina khaye saunda hai', 'sau vaar kha sakda hai']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_food'
                    },
                    {
                        'template': 'College vich {situation} te {punchline}.',
                        'vars': {
                            'situation': ['exam da time', 'canteen vich', 'lab vich', 'presentation', 'class vich'],
                            'punchline': ['sab mobile chuk ke baith gaye', 'koi nahi aaya', 'sab ghum gaye', 'teacher vi has paya', 'sab der ho gaye']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Indian_student_life'
                    },
                    {
                        'template': '{place} vich {event} hon te {outcome}.',
                        'vars': {
                            'place': ['pind', 'shehar', 'college', 'office', 'ghar'],
                            'event': ['meeting', 'party', 'samagam', 'teohar'],
                            'outcome': ['sab der ho gaye', 'kuch vi nahi hoya', 'sab khush rahe', 'mazaak ho gaya']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{person} da {possession} {description} hai.',
                        'vars': {
                            'person': ['mera', 'tera', 'usda', 'sada'],
                            'possession': ['ghar', 'gaddi', 'phone', 'kam'],
                            'description': ['bahut vadia', 'bahut purana', 'bahut nava', 'bahut vadda']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': 'Khet vich {activity} kade samte {observation}.',
                        'vars': {
                            'activity': ['kam', 'kheti', 'sinchai'],
                            'observation': ['suraj bahut tez si', 'hava chal rahi si', 'baarish aayi', 'mosam suhavana si']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_rural'
                    }
                ],
                'code_mixed': [
                    {
                        'template': 'When {person} did {action}, {reaction} happened.',
                        'vars': {
                            'person': ['my dad', 'my mom', 'my brother', 'my friend', 'the sarpanch', 'my uncle', 'my aunt'],
                            'action': ['cooking', 'driving', 'calling', 'singing', 'joking', 'working', 'talking'],
                            'reaction': ['everyone laughed', 'chaos in the house', 'nobody believed it', 'everything got fixed', 'nobody understood']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{person} loves {food} so much that {exaggeration}.',
                        'vars': {
                            'person': ['my uncle', 'my aunt', 'my cousin', 'neighbor uncle', 'my grandpa', 'my grandma'],
                            'food': ['makki roti', 'sarson paratha', 'paneer', 'chole', 'gulgule', 'lassi', 'kadi'],
                            'exaggeration': ['dreams about it daily', 'has a stock at home', 'counts calories without eating', 'can eat it 100 times']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_food'
                    },
                    {
                        'template': 'At the wedding, {situation} and {punchline}.',
                        'vars': {
                            'situation': ['during the ceremony', 'at the reception', 'during rituals', 'during the rounds', 'at the shadi'],
                            'punchline': ['everyone was on their phones', 'started watching TV', 'nothing got done', 'everything went wrong', 'everyone got tired']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_wedding'
                    },
                    {
                        'template': 'In {place}, {event} and {outcome}.',
                        'vars': {
                            'place': ['the village', 'the city', 'college', 'the office', 'home'],
                            'event': ['a meeting', 'a party', 'a gathering', 'a festival'],
                            'outcome': ['everyone was late', 'nothing happened', 'everyone was happy', 'it became a joke']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{person} has a {possession} that is {description}.',
                        'vars': {
                            'person': ['I', 'you', 'he', 'we'],
                            'possession': ['house', 'car', 'phone', 'job'],
                            'description': ['very good', 'very old', 'very new', 'very big']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': 'While {activity} in the field, {observation}.',
                        'vars': {
                            'activity': ['working', 'farming', 'irrigating'],
                            'observation': ['the sun was very hot', 'the wind was blowing', 'it rained', 'the weather was nice']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_rural'
                    }
                ]
            },
            'sarcasm': {
                'gurmukhi': [
                    {
                        'template': 'ਵਾਹ ਜੀ {person}, {compliment}—ਬਸ {reality}।',
                        'vars': {
                            'person': ['ਤੁਸੀਂ', 'ਤੂੰ', 'ਇਹ ਬੰਦਾ', 'ਇਹ ਕੰਮ', 'ਇਹ ਪਲਾਨ'],
                            'compliment': ['ਕਿੰਨਾ ਵਧੀਆ ਕੰਮ ਕੀਤਾ', 'ਕਿੰਨੀ ਮਿਹਨਤ ਕੀਤੀ', 'ਕਿੰਨਾ ਸਮਾਰਟ ਹੋ', 'ਕਿੰਨਾ ਤੇਜ਼ ਹੋ', 'ਕਿੰਨੀ ਚਤੁਰਾਈ ਹੈ'],
                            'reality': ['ਹੁਣ ਇਸਨੂੰ ਦੁਬਾਰਾ ਨਾ ਕਰੀਂ', 'ਕੁਝ ਹੋਇਆ ਨਹੀਂ', 'ਸਭ ਗਲਤ ਹੈ', 'ਸਮਾਂ ਬਰਬਾਦ ਹੋ ਗਿਆ', 'ਸਭ ਥੱਕ ਗਏ']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{person} ਤਾਂ {exaggeration} ਹੈ, ਪਰ {contrast}।',
                        'vars': {
                            'person': ['ਇਹ', 'ਤੂੰ', 'ਇਹ ਕੰਮ', 'ਇਹ ਪਲਾਨ', 'ਇਹ ਵਿਚਾਰ'],
                            'exaggeration': ['ਬਹੁਤ ਹੀਰੋ ਹੈ', 'ਬਹੁਤ ਸਿਆਣਾ ਹੈ', 'ਬਹੁਤ ਮਿਹਨਤੀ ਹੈ', 'ਬਹੁਤ ਅਮੀਰ ਹੈ', 'ਬਹੁਤ ਮਸ਼ਹੂਰ ਹੈ'],
                            'contrast': ['ਦੁਨੀਆ ਨੂੰ ਪਤਾ ਨਹੀਂ', 'ਕੰਮ ਨਹੀਂ ਕਰਦਾ', 'ਹਮੇਸ਼ਾ ਦੇਰ ਹੁੰਦਾ ਹੈ', 'ਪੈਸੇ ਨਹੀਂ ਦਿੰਦਾ', 'ਕਿਸੇ ਨੂੰ ਪਤਾ ਨਹੀਂ']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_banter'
                    },
                    {
                        'template': '{situation} ਵਿੱਚ ਤਾਂ {punchline}।',
                        'vars': {
                            'situation': ['ਇਹ ਮੀਟਿੰਗ', 'ਇਹ ਕਲਾਸ', 'ਇਹ ਪਾਰਟੀ', 'ਇਹ ਯਾਤਰਾ'],
                            'punchline': ['ਸਭ ਬਹੁਤ ਸੀਰੀਅਸ ਸਨ', 'ਕੋਈ ਨਹੀਂ ਆਇਆ', 'ਸਭ ਮਜ਼ਾਕ ਕਰ ਰਹੇ ਸਨ', 'ਸਭ ਸੌਂ ਰਹੇ ਸਨ']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    }
                ],
                'romanized': [
                    {
                        'template': 'Wah ji {person}, {compliment}—bas {reality}.',
                        'vars': {
                            'person': ['tusi', 'tu', 'eh banda', 'eh kam', 'eh plan', 'eh vichar'],
                            'compliment': ['kina vadia kam kita', 'kini mehnat kitti', 'kina smart ho', 'kina tez ho', 'kini chaturai hai'],
                            'reality': ['hun isnu dubara na kari', 'kuch hoya nahi', 'sab galat hai', 'saman barbaad ho gaya', 'sab thak gaye']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{person} taan {exaggeration} hai, par {contrast}.',
                        'vars': {
                            'person': ['eh', 'tu', 'eh kam', 'eh plan', 'eh vichar'],
                            'exaggeration': ['bahut hero hai', 'bahut siyana hai', 'bahut mehnati hai', 'bahut ameer hai', 'bahut mashhoor hai'],
                            'contrast': ['kis nu nahi pata', 'kam nahi karda', 'hamesha der hunda hai', 'paise nahi dinda', 'kis nu nahi pata']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_banter'
                    },
                    {
                        'template': '{situation} vich taan {punchline}.',
                        'vars': {
                            'situation': ['eh meeting', 'eh class', 'eh party', 'eh yatra'],
                            'punchline': ['sab bahut serious si', 'koi nahi aaya', 'sab mazaak kar rahe si', 'sab son rahe si']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    }
                ],
                'code_mixed': [
                    {
                        'template': 'Wow {person}, {compliment}—but {reality}.',
                        'vars': {
                            'person': ['you', 'this guy', 'this work', 'this plan', 'this idea'],
                            'compliment': ['great job', 'so hardworking', 'so smart', 'so fast', 'so clever'],
                            'reality': ['never do this again', 'nothing happened', 'everything is wrong', 'time wasted', 'everyone is tired']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{person} is {exaggerated}, but {contrast}.',
                        'vars': {
                            'person': ['he', 'she', 'this', 'that', 'it'],
                            'exaggerated': ['such a hero', 'so smart', 'so hardworking', 'so rich', 'so famous'],
                            'contrast': ['nobody knows', 'does no work', 'always late', 'never pays', 'nobody cares']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_banter'
                    },
                    {
                        'template': 'In {situation}, {punchline}.',
                        'vars': {
                            'situation': ['this meeting', 'this class', 'this party', 'this trip'],
                            'punchline': ['everyone was very serious', 'nobody came', 'everyone was joking', 'everyone was sleeping']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    }
                ]
            },
            'dark_humor': {
                'gurmukhi': [
                    {
                        'template': '{situation} ਤਾਂ {dark_punchline}।',
                        'vars': {
                            'situation': ['ਮੇਰੀ ਜ਼ਿੰਦਗੀ', 'ਮੇਰਾ ਕੰਮ', 'ਮੇਰੀ ਪੜ੍ਹਾਈ', 'ਮੇਰਾ ਭਵਿੱਖ', 'ਮੇਰਾ ਦਿਨ'],
                            'dark_punchline': ['ਇੰਨੀ ਖੁਸ਼ਹਾਲ ਹੈ ਕਿ ਕੁਝ ਬਚਿਆ ਨਹੀਂ', 'ਇੰਨੀ ਵਧੀਆ ਹੈ ਕਿ ਹੱਸਦੇ ਹੋਏ ਰੋਂਦਾ ਹਾਂ', 'ਇੰਨੀ ਸਫਲ ਹੈ ਕਿ ਸਾਰੀ ਉਮਰ ਇੰਤਜ਼ਾਰ ਕਰਦਾ ਰਿਹਾ', 'ਇੰਨੀ ਵਧੀਆ ਹੈ ਕਿ ਭੁੱਲ ਜਾਂਦਾ ਹਾਂ', 'ਇੰਨੀ ਵਧੀਆ ਹੈ ਕਿ ਮੈਨੂੰ ਯਾਦ ਨਹੀਂ ਰਹਿੰਦਾ']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_syaapa'
                    },
                    {
                        'template': 'ਜਦੋਂ {event} ਹੋਇਆ, ਤਾਂ {dark_reaction}।',
                        'vars': {
                            'event': ['ਮੈਨੂੰ ਨੌਕਰੀ ਮਿਲੀ', 'ਮੈਂ ਪਾਸ ਹੋ ਗਿਆ', 'ਮੇਰਾ ਕੰਮ ਖਤਮ ਹੋਇਆ', 'ਮੇਰਾ ਦਿਨ ਚੰਗਾ ਗੁਜ਼ਰਿਆ'],
                            'dark_reaction': ['ਮੈਂ ਸ਼ੁਕਰਗੁਜ਼ਾਰ ਹਾਂ ਪਰ ਥੱਕ ਗਿਆ', 'ਮੈਂ ਖੁਸ਼ ਹਾਂ ਪਰ ਚਿੰਤਿਤ ਹਾਂ', 'ਮੈਂ ਰਾਹਤ ਮਹਿਸੂਸ ਕਰਦਾ ਹਾਂ ਪਰ ਉਦਾਸੀਨ ਹਾਂ', 'ਮੈਂ ਖੁਸ਼ ਹਾਂ ਪਰ ਕੀ ਕਰਾਂ']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_syaapa'
                    }
                ],
                'romanized': [
                    {
                        'template': '{situation} taan {dark_punchline}.',
                        'vars': {
                            'situation': ['meri zindagi', 'mera kam', 'meri padhai', 'mera bhavish', 'mera din'],
                            'dark_punchline': ['itni khush hai ki kuch bacha nahi', 'itni vadia hai ki hasde roya', 'itni safal hai ki sari umr intezar karda', 'itni vadia hai ki bhul janda', 'itni vadia hai ki mainu yaad nahi rehnda']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_syaapa'
                    },
                    {
                        'template': 'Jadon {event} hoya, taan {dark_reaction}.',
                        'vars': {
                            'event': ['mainu naukri mili', 'main pass ho gaya', 'mera khatam hoya', 'mera din changa guzara'],
                            'dark_reaction': ['main shukarguzar haan par thak gaya', 'main khush haan par chintit haan', 'main relief mehsoos karda haan par udaaseen haan', 'main khush haan par ki kara']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_syaapa'
                    }
                ],
                'code_mixed': [
                    {
                        'template': 'My {situation} is {dark_punchline}.',
                        'vars': {
                            'situation': ['life', 'work', 'studies', 'future', 'day'],
                            'dark_punchline': ['so perfect I forgot what happiness is', 'so great I laugh while crying', 'so successful I wait my whole life', 'so amazing I forget to exist', 'so wonderful I forget to care']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': 'When {event} happened, {dark_reaction}.',
                        'vars': {
                            'event': ['I got a job', 'I passed', 'work finished', 'day went well'],
                            'dark_reaction': ['I was grateful but tired', 'I was happy but worried', 'I felt relief but indifferent', 'I was happy but what now']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    }
                ]
            },
            'offensive_humor': {
                'gurmukhi': [
                    {
                        'template': '{person} ਤਾਂ {insult} ਹੈ, ਪਰ {softener}।',
                        'vars': {
                            'person': ['ਇਹ', 'ਤੂੰ', 'ਇਹ ਬੰਦਾ'],
                            'insult': ['ਬਹੁਤ ਬੇਵਕੂਫ਼ ਹੈ', 'ਬਹੁਤ ਆਲਸੀ ਹੈ', 'ਬਹੁਤ ਬੇਰੁੱਖ ਹੈ', 'ਬਹੁਤ ਬੇਸਮਝ ਹੈ'],
                            'softener': ['ਦਿਲ ਦੀ ਮੁਰਾਦ ਹੈ', 'ਮਜ਼ਾਕ ਕਰ ਰਿਹਾ ਹੈ', 'ਸਾਡਾ ਆਪਣਾ ਹੈ', 'ਪਰ ਦਿਲ ਦਾ ਹੈ']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_banter',
                        'offensive_intensity': 'mild'
                    },
                    {
                        'template': '{situation} ਵਿੱਚ {teasing}।',
                        'vars': {
                            'situation': ['ਇਹ ਕੰਮ', 'ਇਹ ਵਿਚਾਰ', 'ਇਹ ਯੋਜਨਾ'],
                            'teasing': ['ਕੋਈ ਨਹੀਂ ਸਮਝਦਾ', 'ਸਭ ਹੱਸਦੇ ਹਨ', 'ਕੋਈ ਨਹੀਂ ਮੰਨਦਾ']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_banter',
                        'offensive_intensity': 'mild'
                    }
                ],
                'romanized': [
                    {
                        'template': '{person} taan {insult}, par {softener}.',
                        'vars': {
                            'person': ['eh', 'tu', 'eh banda'],
                            'insult': ['bahut bewaqoof hai', 'bahut aalsi hai', 'bahut berukh hai', 'bahut besamajh hai'],
                            'softener': ['dil di murad hai', 'mazaak kar reha hai', 'sada apna hai', 'par dil da hai']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_banter',
                        'offensive_intensity': 'mild'
                    },
                    {
                        'template': '{situation} vich {teasing}.',
                        'vars': {
                            'situation': ['eh kam', 'eh vichar', 'eh yojaana'],
                            'teasing': ['koi nahi samajhda', 'sab hasde han', 'koi nahi manda']
                        },
                        'cultural_dep': 'yes',
                        'cultural_cat': 'Punjabi_banter',
                        'offensive_intensity': 'mild'
                    }
                ],
                'code_mixed': [
                    {
                        'template': '{person} is {insult}, but {softener}.',
                        'vars': {
                            'person': ['this guy', 'you', 'this person'],
                            'insult': ['so clueless', 'so lazy', 'so rude', 'so silly'],
                            'softener': ['we love him anyway', 'just kidding', 'family is family', 'but has a good heart']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none',
                        'offensive_intensity': 'mild'
                    },
                    {
                        'template': 'In {situation}, {teasing}.',
                        'vars': {
                            'situation': ['this work', 'this idea', 'this plan'],
                            'teasing': ['nobody understands', 'everyone laughs', 'nobody agrees']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none',
                        'offensive_intensity': 'mild'
                    }
                ]
            },
            'non_humorous': {
                'gurmukhi': [
                    {
                        'template': '{person} {action} ਕਰ ਰਿਹਾ ਹੈ।',
                        'vars': {
                            'person': ['ਮੈਂ', 'ਤੁਸੀਂ', 'ਉਹ', 'ਮੇਰਾ ਭਰਾ', 'ਮੇਰੀ ਭੈਣ', 'ਮੇਰਾ ਦੋਸਤ'],
                            'action': ['ਖਾਣਾ', 'ਪੜ੍ਹਾਈ', 'ਕੰਮ', 'ਸੌਣਾ', 'ਗੱਲ ਕਰਨਾ', 'ਖੇਡਣਾ']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{time} ਵਜੇ {event} ਹੋਵੇਗਾ।',
                        'vars': {
                            'time': ['ਸਵੇਰੇ 10', 'ਦੁਪਹਿਰ 2', 'ਸ਼ਾਮ 5', 'ਰਾਤ 8'],
                            'event': ['ਮੀਟਿੰਗ', 'ਕਲਾਸ', 'ਵਿਆਹ', 'ਯਾਤਰਾ', 'ਪਾਰਟੀ']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{place} ਵਿੱਚ {activity} ਹੋ ਰਿਹਾ ਹੈ।',
                        'vars': {
                            'place': ['ਘਰ', 'ਦਫ਼ਤਰ', 'ਕਾਲਜ', 'ਪਿੰਡ'],
                            'activity': ['ਕੰਮ', 'ਮੀਟਿੰਗ', 'ਕਲਾਸ', 'ਤਿਉਹਾਰ']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    }
                ],
                'romanized': [
                    {
                        'template': '{person} {action} kar reha hai.',
                        'vars': {
                            'person': ['main', 'tusi', 'oh', 'mera bhai', 'meri behen', 'mera dost'],
                            'action': ['khana', 'padhai', 'kam', 'sona', 'gal karna', 'khedna']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{time} vaje {event} hovega.',
                        'vars': {
                            'time': ['subah 10', 'dopehar 2', 'sham 5', 'raat 8'],
                            'event': ['meeting', 'class', 'viah', 'yatra', 'party']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': '{place} vich {activity} ho reha hai.',
                        'vars': {
                            'place': ['ghar', 'office', 'college', 'pind'],
                            'activity': ['kam', 'meeting', 'class', 'teohar']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    }
                ],
                'code_mixed': [
                    {
                        'template': '{person} is {action}.',
                        'vars': {
                            'person': ['I', 'you', 'he', 'my brother', 'my sister', 'my friend'],
                            'action': ['eating', 'studying', 'working', 'sleeping', 'talking', 'playing']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': 'At {time}, {event} will happen.',
                        'vars': {
                            'time': ['10 AM', '2 PM', '5 PM', '8 PM'],
                            'event': ['meeting', 'class', 'wedding', 'trip', 'party']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    },
                    {
                        'template': 'In {place}, {activity} is happening.',
                        'vars': {
                            'place': ['home', 'office', 'college', 'village'],
                            'activity': ['work', 'meeting', 'class', 'festival']
                        },
                        'cultural_dep': 'no',
                        'cultural_cat': 'none'
                    }
                ]
            }
        }
        
        return templates
    
    def _generate_from_template(self, template: Dict, script_type: str, 
                                primary_label: str) -> List[Dict[str, Any]]:
        """Generate multiple examples from a single template."""
        examples = []
        template_str = template['template']
        vars_dict = template['vars']
        
        # Generate all combinations
        var_names = list(vars_dict.keys())
        
        # Limit combinations to reduce duplicates
        max_combinations = 10  # Reduced from 50 to reduce duplicates
        examples = []
        seen_texts = set()
        
        # Generate random combinations
        attempts = 0
        while len(examples) < max_combinations and attempts < max_combinations * 3:
            combo = {}
            for var_name in var_names:
                combo[var_name] = random.choice(vars_dict[var_name])
            
            text = template_str.format(**combo)
            
            # Skip if we've seen this text before
            if text in seen_texts:
                attempts += 1
                continue
            
            seen_texts.add(text)
            
            # Generate translation
            translation = self._generate_translation(text, script_type, primary_label)
            
            # Generate explanation
            explanation = self._generate_explanation(text, primary_label, template)
            
            self.scenario_counter += 1
            scenario_id = f"s{self.scenario_counter:05d}"
            
            example = {
                'sample_id': f"{primary_label[:3]}_{script_type[:3]}_{scenario_id}",
                'text': text,
                'primary_label': primary_label,
                'script_type': script_type,
                'language': 'pa' if script_type != 'code_mixed' else 'pa-en',
                'english_translation': translation,
                'humour_explanation': explanation,
                'cultural_reference': template.get('cultural_cat', 'none'),
                'cultural_dependency': template.get('cultural_dep', 'no'),
                'cultural_category': template.get('cultural_cat', 'none'),
                'offensive_intensity': template.get('offensive_intensity', 'none'),
                'generation_source': 'synthetic',
                'validation_status': 'machine_generated',
                'scenario_group_id': scenario_id
            }
            examples.append(example)
        
        return examples
    
    def _generate_translation(self, text: str, script_type: str, 
                              primary_label: str) -> str:
        """Generate English translation (placeholder for now)."""
        # This is a simplified translation - in production, use actual translation
        # For now, provide a generic translation note
        return f"[English translation of: {text[:50]}...]"
    
    def _generate_explanation(self, text: str, primary_label: str, 
                              template: Dict) -> str:
        """Generate explanation of the example."""
        if primary_label == 'regular_humor':
            return f"This is a humorous observation about everyday {template.get('cultural_cat', 'life')}."
        elif primary_label == 'sarcasm':
            return "This statement uses irony where the literal meaning contrasts with the intended sarcastic meaning."
        elif primary_label == 'dark_humor':
            return "This uses dark humor by finding comedy in difficult or uncomfortable situations."
        elif primary_label == 'offensive_humor':
            return f"This contains mild teasing that may be considered offensive in some contexts ({template.get('offensive_intensity', 'mild')})."
        else:  # non_humorous
            return "This is a straightforward statement without intended humor or sarcasm."
    
    def generate_batch(self, class_name: str, script_type: str, 
                       target_count: int, batch_size: int = 100):
        """Generate a batch of examples for a specific class and script type."""
        templates = self.templates[class_name][script_type]
        
        generated = []
        batch_num = 0
        
        while len(generated) < target_count:
            batch_examples = []
            
            for template in templates:
                examples = self._generate_from_template(template, script_type, class_name)
                batch_examples.extend(examples)
            
            # Shuffle and take what we need
            random.shuffle(batch_examples)
            needed = min(batch_size, target_count - len(generated))
            batch_examples = batch_examples[:needed]
            
            generated.extend(batch_examples)
            
            # Save batch
            batch_file = self.batch_dir / f"batch_{class_name}_{script_type}_{batch_num:03d}.csv"
            with open(batch_file, 'w', encoding='utf-8', newline='') as f:
                if batch_examples:
                    writer = csv.DictWriter(f, fieldnames=batch_examples[0].keys())
                    writer.writeheader()
                    writer.writerows(batch_examples)
            
            print(f"[BATCH {batch_num}] Generated {len(batch_examples)} examples "
                  f"for {class_name}/{script_type} (total: {len(generated)}/{target_count})")
            
            batch_num += 1
        
        return generated
    
    def save_master_dataset(self):
        """Save all generated records to master CSV."""
        if self.generated_records:
            with open(self.master_file, 'w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.generated_records[0].keys())
                writer.writeheader()
                writer.writerows(self.generated_records)
            print(f"[INFO] Saved {len(self.generated_records)} records to {self.master_file}")
    
    def add_records(self, records: List[Dict[str, Any]]):
        """Add records to the dataset."""
        self.generated_records.extend(records)
        self.save_master_dataset()
    
    def generate_full_dataset(self):
        """Generate the complete 5,000 instance dataset."""
        targets = {
            'regular_humor': {'gurmukhi': 400, 'romanized': 350, 'code_mixed': 250},
            'sarcasm': {'gurmukhi': 400, 'romanized': 350, 'code_mixed': 250},
            'dark_humor': {'gurmukhi': 400, 'romanized': 350, 'code_mixed': 250},
            'offensive_humor': {'gurmukhi': 400, 'romanized': 350, 'code_mixed': 250},
            'non_humorous': {'gurmukhi': 400, 'romanized': 350, 'code_mixed': 250}
        }
        
        print("="*60)
        print("GENERATING SYNTHETIC PUNJABI HUMOUR DATASET")
        print("="*60)
        
        for class_name, script_targets in targets.items():
            print(f"\n[CLASS] {class_name}")
            for script_type, target_count in script_targets.items():
                print(f"  [SCRIPT] {script_type}: target={target_count}")
                records = self.generate_batch(class_name, script_type, target_count)
                self.add_records(records)
        
        print("\n" + "="*60)
        print(f"DATASET GENERATION COMPLETE: {len(self.generated_records)} records")
        print("="*60)


if __name__ == "__main__":
    output_dir = Path(__file__).parent
    generator = PunjabiHumorGenerator(output_dir)
    generator.generate_full_dataset()
