"""
Audit the existing 1,650 unique records.
"""

import csv
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher


class DatasetAuditor:
    """Audit the existing unique dataset."""
    
    def __init__(self, dataset_path: Path):
        self.dataset_path = Path(dataset_path)
        self.df = None
        self.issues = defaultdict(list)
        self.load_dataset()
    
    def load_dataset(self):
        """Load the dataset."""
        self.df = pd.read_csv(self.dataset_path)
        print(f"[INFO] Loaded {len(self.df)} records")
    
    def analyze_class_distribution(self):
        """Analyze distribution by class."""
        class_counts = Counter(self.df['primary_label'])
        print("\n[CLASS DISTRIBUTION]")
        for label, count in sorted(class_counts.items()):
            print(f"  {label}: {count}")
        return class_counts
    
    def analyze_script_distribution(self):
        """Analyze distribution by script type."""
        script_counts = Counter(self.df['script_type'])
        print("\n[SCRIPT DISTRIBUTION]")
        for script, count in sorted(script_counts.items()):
            print(f"  {script}: {count}")
        return script_counts
    
    def analyze_class_script_combination(self):
        """Analyze distribution by class and script combination."""
        print("\n[CLASS x SCRIPT DISTRIBUTION]")
        combo_counts = self.df.groupby(['primary_label', 'script_type']).size()
        for (label, script), count in combo_counts.items():
            print(f"  {label}/{script}: {count}")
        return combo_counts
    
    def check_placeholder_translations(self):
        """Check for placeholder translations."""
        placeholder_pattern = r"\[English translation of:"
        placeholder_count = self.df['english_translation'].str.contains(
            placeholder_pattern, na=False, regex=True
        ).sum()
        
        print(f"\n[PLACEHOLDER TRANSLATIONS]")
        print(f"  Records with placeholder translations: {placeholder_count}")
        print(f"  Percentage: {placeholder_count/len(self.df)*100:.1f}%")
        
        if placeholder_count > 0:
            self.issues['placeholder_translations'] = placeholder_count
        
        return placeholder_count
    
    def analyze_text_length_distribution(self):
        """Analyze text length distribution."""
        print("\n[TEXT LENGTH DISTRIBUTION]")
        self.df['text_length'] = self.df['text'].str.len()
        print(f"  Mean: {self.df['text_length'].mean():.1f}")
        print(f"  Median: {self.df['text_length'].median():.1f}")
        print(f"  Min: {self.df['text_length'].min()}")
        print(f"  Max: {self.df['text_length'].max()}")
        
        # Flag very short or very long texts
        very_short = (self.df['text_length'] < 10).sum()
        very_long = (self.df['text_length'] > 200).sum()
        
        print(f"  Very short (<10 chars): {very_short}")
        print(f"  Very long (>200 chars): {very_long}")
        
        if very_short > 0:
            self.issues['very_short_texts'] = very_short
        if very_long > 0:
            self.issues['very_long_texts'] = very_long
    
    def analyze_scenario_diversity(self):
        """Analyze scenario diversity."""
        print("\n[SCENARIO DIVERSITY]")
        unique_scenarios = self.df['scenario_group_id'].nunique()
        print(f"  Unique scenario_group_ids: {unique_scenarios}")
        
        # Check scenario distribution
        scenario_counts = Counter(self.df['scenario_group_id'])
        max_scenarios = scenario_counts.most_common(10)
        
        print(f"  Top 10 scenario frequencies:")
        for scenario_id, count in max_scenarios:
            print(f"    {scenario_id}: {count} records")
        
        # Flag scenarios with too many records (potential template repetition)
        high_freq_scenarios = [(sid, cnt) for sid, cnt in scenario_counts.items() if cnt > 5]
        print(f"  Scenarios with >5 records: {len(high_freq_scenarios)}")
        
        if high_freq_scenarios:
            self.issues['high_frequency_scenarios'] = len(high_freq_scenarios)
    
    def detect_near_duplicate_clusters(self, threshold=0.85):
        """Detect near-duplicate clusters."""
        print(f"\n[NEAR-DUPLICATE CLUSTERS (threshold={threshold})]")
        
        texts = self.df['text'].tolist()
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
        
        print(f"  Near-duplicate clusters found: {len(clusters)}")
        
        cluster_sizes = [len(c) for c in clusters]
        if cluster_sizes:
            print(f"  Average cluster size: {sum(cluster_sizes)/len(cluster_sizes):.1f}")
            print(f"  Max cluster size: {max(cluster_sizes)}")
        
        # Flag large clusters
        large_clusters = [c for c in clusters if len(c) > 3]
        print(f"  Clusters with >3 records: {len(large_clusters)}")
        
        if large_clusters:
            self.issues['large_near_duplicate_clusters'] = len(large_clusters)
        
        return clusters
    
    def analyze_cultural_dependency(self):
        """Analyze cultural dependency marking."""
        print("\n[CULTURAL DEPENDENCY]")
        dep_counts = Counter(self.df['cultural_dependency'])
        for dep, count in dep_counts.items():
            print(f"  {dep}: {count}")
        
        # Check cultural_category distribution
        cat_counts = Counter(self.df['cultural_category'])
        print("\n[CULTURAL CATEGORIES]")
        for cat, count in cat_counts.most_common(10):
            print(f"  {cat}: {count}")
    
    def analyze_offensive_intensity(self):
        """Analyze offensive intensity distribution."""
        print("\n[OFFENSIVE INTENSITY]")
        intensity_counts = Counter(self.df['offensive_intensity'])
        for intensity, count in intensity_counts.items():
            print(f"  {intensity}: {count}")
    
    def analyze_validation_status(self):
        """Analyze validation status."""
        print("\n[VALIDATION STATUS]")
        status_counts = Counter(self.df['validation_status'])
        for status, count in status_counts.items():
            print(f"  {status}: {count}")
    
    def check_repetitive_structures(self):
        """Check for repetitive sentence structures."""
        print("\n[REPETITIVE STRUCTURES]")
        
        # Check for common starting phrases
        starts = [text[:20] for text in self.df['text']]
        start_counts = Counter(starts)
        
        print("  Top 10 most common text starts:")
        for start, count in start_counts.most_common(10):
            print(f"    '{start}...': {count} records")
        
        # Flag highly repetitive starts
        repetitive_starts = [(s, c) for s, c in start_counts.items() if c > 10]
        print(f"  Starts appearing >10 times: {len(repetitive_starts)}")
        
        if repetitive_starts:
            self.issues['repetitive_starts'] = len(repetitive_starts)
    
    def generate_audit_report(self):
        """Generate comprehensive audit report."""
        print("="*60)
        print("DATASET AUDIT REPORT")
        print("="*60)
        
        self.analyze_class_distribution()
        self.analyze_script_distribution()
        self.analyze_class_script_combination()
        self.check_placeholder_translations()
        self.analyze_text_length_distribution()
        self.analyze_scenario_diversity()
        self.detect_near_duplicate_clusters()
        self.analyze_cultural_dependency()
        self.analyze_offensive_intensity()
        self.analyze_validation_status()
        self.check_repetitive_structures()
        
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
    auditor = DatasetAuditor(dataset_path)
    issues = auditor.generate_audit_report()
