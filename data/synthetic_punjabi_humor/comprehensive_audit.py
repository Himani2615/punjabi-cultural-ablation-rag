"""
Comprehensive audit of existing dataset for quality issues.
"""

import csv
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import re


class DatasetQualityAuditor:
    """Audit dataset for quality issues."""
    
    def __init__(self, dataset_path: Path):
        self.dataset_path = Path(dataset_path)
        self.df = None
        self.issues = defaultdict(list)
        self.load_dataset()
    
    def load_dataset(self):
        """Load the dataset."""
        self.df = pd.read_csv(self.dataset_path)
        print(f"[INFO] Loaded {len(self.df)} records")
    
    def check_placeholder_translations(self):
        """Check for placeholder translations."""
        placeholder_patterns = [
            r"\[English translation of:",
            r"\[Translation:",
            r"\[TODO:",
            r"\[PLACEHOLDER:",
            r"N/A",
            r"placeholder",
            r"TODO"
        ]
        
        placeholder_count = 0
        for pattern in placeholder_patterns:
            count = self.df['english_translation'].str.contains(pattern, na=False, regex=True).sum()
            placeholder_count += count
        
        # Also check for very short translations (likely placeholders)
        short_translations = (self.df['english_translation'].str.len() < 10).sum()
        
        total_issues = placeholder_count + short_translations
        print(f"[PLACEHOLDER TRANSLATIONS] {total_issues} records")
        print(f"  Pattern matches: {placeholder_count}")
        print(f"  Short translations (<10 chars): {short_translations}")
        
        if total_issues > 0:
            self.issues['placeholder_translations'] = total_issues
        
        return total_issues
    
    def check_incomplete_examples(self):
        """Check for incomplete or truncated examples."""
        incomplete_count = 0
        
        # Check for very short texts
        short_texts = (self.df['text'].str.len() < 10).sum()
        incomplete_count += short_texts
        
        # Check for texts ending with incomplete punctuation
        incomplete_punctuation = self.df['text'].str.endswith(('...', '…', ',', ';', ':')).sum()
        incomplete_count += incomplete_punctuation
        
        # Check for texts with unbalanced brackets/quotes
        unbalanced = 0
        for text in self.df['text']:
            if text.count('(') != text.count(')') or text.count('[') != text.count(']'):
                unbalanced += 1
        incomplete_count += unbalanced
        
        print(f"[INCOMPLETE EXAMPLES] {incomplete_count} records")
        print(f"  Short texts (<10 chars): {short_texts}")
        print(f"  Incomplete punctuation: {incomplete_punctuation}")
        print(f"  Unbalanced brackets: {unbalanced}")
        
        if incomplete_count > 0:
            self.issues['incomplete_examples'] = incomplete_count
        
        return incomplete_count
    
    def check_exact_duplicates(self):
        """Check for exact duplicate texts."""
        duplicate_texts = self.df['text'].duplicated().sum()
        print(f"[EXACT DUPLICATES] {duplicate_texts} records")
        
        if duplicate_texts > 0:
            self.issues['exact_duplicates'] = duplicate_texts
        
        return duplicate_texts
    
    def check_near_duplicates(self, threshold=0.85):
        """Check for near-duplicate texts."""
        texts = self.df['text'].tolist()
        near_duplicate_pairs = 0
        clusters = []
        visited = set()
        
        for i in range(len(texts)):
            if i in visited:
                continue
            
            cluster = [i]
            for j in range(i+1, len(texts)):
                if j in visited:
                    continue
                
                similarity = SequenceMatcher(None, texts[i], texts[j]).ratio()
                if similarity >= threshold:
                    cluster.append(j)
                    visited.add(j)
            
            if len(cluster) > 1:
                clusters.append(cluster)
                visited.add(i)
                near_duplicate_pairs += len(cluster) - 1
        
        print(f"[NEAR-DUPLICATES] {near_duplicate_pairs} pairs in {len(clusters)} clusters")
        
        if near_duplicate_pairs > 0:
            self.issues['near_duplicates'] = near_duplicate_pairs
        
        return near_duplicate_pairs, clusters
    
    def check_label_consistency(self):
        """Check for label consistency issues."""
        valid_labels = ['regular_humor', 'sarcasm', 'dark_humor', 'offensive_humor', 'non_humorous']
        invalid_labels = self.df[~self.df['primary_label'].isin(valid_labels)]
        
        print(f"[INVALID LABELS] {len(invalid_labels)} records")
        
        if len(invalid_labels) > 0:
            self.issues['invalid_labels'] = len(invalid_labels)
        
        return len(invalid_labels)
    
    def check_script_consistency(self):
        """Check for script type consistency."""
        valid_scripts = ['gurmukhi', 'romanized', 'code_mixed']
        invalid_scripts = self.df[~self.df['script_type'].isin(valid_scripts)]
        
        print(f"[INVALID SCRIPTS] {len(invalid_scripts)} records")
        
        if len(invalid_scripts) > 0:
            self.issues['invalid_scripts'] = len(invalid_scripts)
        
        return len(invalid_scripts)
    
    def check_language_script_consistency(self):
        """Check for language-script consistency."""
        inconsistencies = 0
        
        for _, row in self.df.iterrows():
            script = row['script_type']
            language = row['language']
            text = row['text']
            
            # Check if Gurmukhi text has Gurmukhi characters
            if script == 'gurmukhi':
                # Gurmukhi Unicode range: 0A00-0A7F
                has_gurmukhi = any('\u0A00' <= char <= '\u0A7F' for char in text)
                if not has_gurmukhi:
                    inconsistencies += 1
            
            # Check if Romanized text doesn't have Gurmukhi characters
            elif script == 'romanized':
                has_gurmukhi = any('\u0A00' <= char <= '\u0A7F' for char in text)
                if has_gurmukhi:
                    inconsistencies += 1
        
        print(f"[LANGUAGE-SCRIPT INCONSISTENCIES] {inconsistencies} records")
        
        if inconsistencies > 0:
            self.issues['language_script_inconsistencies'] = inconsistencies
        
        return inconsistencies
    
    def check_cultural_dependency(self):
        """Check cultural dependency marking."""
        valid_deps = ['yes', 'no']
        invalid_deps = self.df[~self.df['cultural_dependency'].isin(valid_deps)]
        
        print(f"[INVALID CULTURAL DEPENDENCY] {len(invalid_deps)} records")
        
        if len(invalid_deps) > 0:
            self.issues['invalid_cultural_dependency'] = len(invalid_deps)
        
        return len(invalid_deps)
    
    def check_validation_status(self):
        """Check validation status."""
        status_counts = Counter(self.df['validation_status'])
        print(f"[VALIDATION STATUS]")
        for status, count in status_counts.items():
            print(f"  {status}: {count}")
        
        # Check for human_validated without actual validation
        human_validated = status_counts.get('human_validated', 0)
        if human_validated > 0:
            print(f"[WARNING] {human_validated} records marked as human_validated")
            self.issues['unverified_human_validation'] = human_validated
        
        return status_counts
    
    def calculate_quality_score(self):
        """Calculate overall quality score."""
        total_records = len(self.df)
        total_issues = sum(self.issues.values())
        
        # Weight different issues
        weights = {
            'placeholder_translations': 3.0,
            'incomplete_examples': 2.0,
            'exact_duplicates': 2.0,
            'near_duplicates': 1.5,
            'invalid_labels': 3.0,
            'invalid_scripts': 3.0,
            'language_script_inconsistencies': 2.0,
            'invalid_cultural_dependency': 1.0,
            'unverified_human_validation': 2.0
        }
        
        weighted_issues = sum(self.issues.get(issue, 0) * weight for issue, weight in weights.items())
        quality_score = max(0, 1.0 - (weighted_issues / total_records))
        
        print(f"\n[QUALITY SCORE] {quality_score:.2%}")
        print(f"  Total records: {total_records}")
        print(f"  Total issues: {total_issues}")
        print(f"  Weighted issues: {weighted_issues:.1f}")
        
        return quality_score
    
    def generate_audit_report(self):
        """Generate comprehensive audit report."""
        print("="*60)
        print("COMPREHENSIVE DATASET AUDIT")
        print("="*60)
        
        self.check_placeholder_translations()
        self.check_incomplete_examples()
        self.check_exact_duplicates()
        self.check_near_duplicates()
        self.check_label_consistency()
        self.check_script_consistency()
        self.check_language_script_consistency()
        self.check_cultural_dependency()
        self.check_validation_status()
        self.calculate_quality_score()
        
        print("\n" + "="*60)
        print("ISSUES SUMMARY")
        print("="*60)
        for issue, count in self.issues.items():
            print(f"  {issue}: {count}")
        
        print("\n" + "="*60)
        print("AUDIT COMPLETE")
        print("="*60)
        
        return dict(self.issues)


if __name__ == "__main__":
    dataset_path = Path(__file__).parent / "punjabi_humor_unique.csv"
    auditor = DatasetQualityAuditor(dataset_path)
    issues = auditor.generate_audit_report()
