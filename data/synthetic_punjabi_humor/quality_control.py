"""
Quality Control for Synthetic Punjabi Humour Dataset
"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import pandas as pd
from sklearn.model_selection import train_test_split


class DatasetQualityControl:
    """Quality control checks for the generated dataset."""
    
    VALID_LABELS = {'regular_humor', 'sarcasm', 'dark_humor', 'offensive_humor', 'non_humorous'}
    VALID_SCRIPTS = {'gurmukhi', 'romanized', 'code_mixed'}
    VALID_LANGUAGES = {'pa', 'pa-en'}
    VALID_CULTURAL_DEP = {'yes', 'no'}
    VALID_OFFENSIVE_INTENSITY = {'none', 'mild', 'moderate', 'high'}
    VALID_VALIDATION_STATUS = {'machine_generated', 'automatically_checked', 'human_validated'}
    
    def __init__(self, dataset_path: Path, output_dir: Path):
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.records = []
        self.flagged_records = []
        self.issues = defaultdict(list)
        
        self._load_dataset()
    
    def _load_dataset(self):
        """Load the dataset CSV."""
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            self.records = list(reader)
        print(f"[INFO] Loaded {len(self.records)} records from {self.dataset_path}")
    
    def _check_duplicates(self):
        """Check for duplicate text entries."""
        text_counts = Counter(r['text'] for r in self.records)
        duplicates = [text for text, count in text_counts.items() if count > 1]
        
        for idx, record in enumerate(self.records):
            if record['text'] in duplicates:
                self.issues['duplicate_text'].append(idx)
                self.flagged_records.append({
                    'sample_id': record['sample_id'],
                    'issue': 'duplicate_text',
                    'details': f"Text appears {text_counts[record['text']]} times"
                })
        
        print(f"[QC] Found {len(duplicates)} duplicate text entries")
    
    def _check_near_duplicates(self, threshold=0.85):
        """Check for near-duplicate entries using string similarity."""
        texts = [r['text'] for r in self.records]
        near_dup_pairs = []
        
        # Check pairs (simplified - in production use MinHash or similar)
        for i in range(len(texts)):
            for j in range(i+1, min(i+100, len(texts))):  # Limit to nearby records
                similarity = SequenceMatcher(None, texts[i], texts[j]).ratio()
                if similarity >= threshold:
                    near_dup_pairs.append((i, j, similarity))
        
        for i, j, sim in near_dup_pairs:
            self.issues['near_duplicate'].append((i, j))
            self.flagged_records.append({
                'sample_id': self.records[i]['sample_id'],
                'issue': 'near_duplicate',
                'details': f"Similar to {self.records[j]['sample_id']} ({sim:.2f})"
            })
        
        print(f"[QC] Found {len(near_dup_pairs)} near-duplicate pairs")
    
    def _check_missing_values(self):
        """Check for missing values in required fields."""
        required_fields = ['sample_id', 'text', 'primary_label', 'script_type', 
                          'language', 'english_translation', 'humour_explanation']
        
        for idx, record in enumerate(self.records):
            for field in required_fields:
                if not record.get(field) or record[field].strip() == '':
                    self.issues['missing_value'].append((idx, field))
                    self.flagged_records.append({
                        'sample_id': record.get('sample_id', 'unknown'),
                        'issue': 'missing_value',
                        'details': f"Missing or empty field: {field}"
                    })
        
        print(f"[QC] Found {len(self.issues['missing_value'])} missing value issues")
    
    def _check_invalid_labels(self):
        """Check for invalid label values."""
        for idx, record in enumerate(self.records):
            if record['primary_label'] not in self.VALID_LABELS:
                self.issues['invalid_label'].append(idx)
                self.flagged_records.append({
                    'sample_id': record['sample_id'],
                    'issue': 'invalid_label',
                    'details': f"Invalid label: {record['primary_label']}"
                })
            
            if record['script_type'] not in self.VALID_SCRIPTS:
                self.issues['invalid_script'].append(idx)
                self.flagged_records.append({
                    'sample_id': record['sample_id'],
                    'issue': 'invalid_script',
                    'details': f"Invalid script: {record['script_type']}"
                })
            
            if record['language'] not in self.VALID_LANGUAGES:
                self.issues['invalid_language'].append(idx)
                self.flagged_records.append({
                    'sample_id': record['sample_id'],
                    'issue': 'invalid_language',
                    'details': f"Invalid language: {record['language']}"
                })
        
        print(f"[QC] Found {len(self.issues['invalid_label'])} invalid labels")
        print(f"[QC] Found {len(self.issues['invalid_script'])} invalid scripts")
        print(f"[QC] Found {len(self.issues['invalid_language'])} invalid languages")
    
    def _check_class_distribution(self):
        """Check class distribution matches targets."""
        class_counts = Counter(r['primary_label'] for r in self.records)
        target_per_class = 1000
        
        for label, count in class_counts.items():
            if count != target_per_class:
                self.issues['class_mismatch'].append((label, count, target_per_class))
        
        print(f"[QC] Class distribution: {dict(class_counts)}")
    
    def _check_script_distribution(self):
        """Check script distribution matches targets."""
        script_counts = Counter(r['script_type'] for r in self.records)
        target_scripts = {'gurmukhi': 2000, 'romanized': 1750, 'code_mixed': 1250}
        
        for script in target_scripts:
            count = script_counts.get(script, 0)
            if count != target_scripts[script]:
                self.issues['script_mismatch'].append((script, count, target_scripts[script]))
        
        print(f"[QC] Script distribution: {dict(script_counts)}")
    
    def _check_language_script_consistency(self):
        """Check that language matches script type."""
        for idx, record in enumerate(self.records):
            if record['script_type'] == 'code_mixed' and record['language'] != 'pa-en':
                self.issues['lang_script_mismatch'].append(idx)
                self.flagged_records.append({
                    'sample_id': record['sample_id'],
                    'issue': 'lang_script_mismatch',
                    'details': f"Code-mixed should have language 'pa-en', got '{record['language']}'"
                })
            elif record['script_type'] != 'code_mixed' and record['language'] != 'pa':
                self.issues['lang_script_mismatch'].append(idx)
                self.flagged_records.append({
                    'sample_id': record['sample_id'],
                    'issue': 'lang_script_mismatch',
                    'details': f"Non-code-mixed should have language 'pa', got '{record['language']}'"
                })
        
        print(f"[QC] Found {len(self.issues['lang_script_mismatch'])} language/script mismatches")
    
    def _check_cultural_dependency_consistency(self):
        """Check cultural dependency marking consistency."""
        for idx, record in enumerate(self.records):
            if record['cultural_dependency'] not in self.VALID_CULTURAL_DEP:
                self.issues['invalid_cultural_dep'].append(idx)
                self.flagged_records.append({
                    'sample_id': record['sample_id'],
                    'issue': 'invalid_cultural_dep',
                    'details': f"Invalid cultural_dependency: {record['cultural_dependency']}"
                })
        
        print(f"[QC] Found {len(self.issues['invalid_cultural_dep'])} invalid cultural_dependency values")
    
    def run_all_checks(self):
        """Run all quality control checks."""
        print("="*60)
        print("RUNNING QUALITY CONTROL CHECKS")
        print("="*60)
        
        self._check_missing_values()
        self._check_invalid_labels()
        self._check_duplicates()
        self._check_near_duplicates()
        self._check_class_distribution()
        self._check_script_distribution()
        self._check_language_script_consistency()
        self._check_cultural_dependency_consistency()
        
        print("\n" + "="*60)
        print("QUALITY CONTROL CHECKS COMPLETE")
        print("="*60)
    
    def save_flagged_samples(self):
        """Save flagged samples to CSV."""
        if self.flagged_records:
            flagged_file = self.output_dir / "flagged_samples.csv"
            with open(flagged_file, 'w', encoding='utf-8', newline='') as f:
                if self.flagged_records:
                    writer = csv.DictWriter(f, fieldnames=self.flagged_records[0].keys())
                    writer.writeheader()
                    writer.writerows(self.flagged_records)
            print(f"[INFO] Saved {len(self.flagged_records)} flagged samples to {flagged_file}")
    
    def generate_report(self):
        """Generate quality control report."""
        report = {
            'total_records': len(self.records),
            'flagged_records': len(self.flagged_records),
            'issues': {
                'duplicate_text': len(self.issues['duplicate_text']),
                'near_duplicate': len(self.issues['near_duplicate']),
                'missing_value': len(self.issues['missing_value']),
                'invalid_label': len(self.issues['invalid_label']),
                'invalid_script': len(self.issues['invalid_script']),
                'invalid_language': len(self.issues['invalid_language']),
                'class_mismatch': len(self.issues['class_mismatch']),
                'script_mismatch': len(self.issues['script_mismatch']),
                'lang_script_mismatch': len(self.issues['lang_script_mismatch']),
                'invalid_cultural_dep': len(self.issues['invalid_cultural_dep']),
            },
            'class_distribution': dict(Counter(r['primary_label'] for r in self.records)),
            'script_distribution': dict(Counter(r['script_type'] for r in self.records)),
            'cultural_dependency_distribution': dict(Counter(r['cultural_dependency'] for r in self.records)),
            'offensive_intensity_distribution': dict(Counter(r['offensive_intensity'] for r in self.records)),
            'validation_status_distribution': dict(Counter(r['validation_status'] for r in self.records)),
        }
        
        # Save JSON report
        report_file = self.output_dir / "quality_control_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        
        # Save markdown report
        md_report = self._generate_markdown_report(report)
        md_file = self.output_dir / "quality_control_report.md"
        with open(md_file, 'w', encoding='utf-8') as f:
            f.write(md_report)
        
        print(f"[INFO] Saved quality control reports to {self.output_dir}")
        
        return report
    
    def _generate_markdown_report(self, report: dict) -> str:
        """Generate markdown report."""
        md = "# Quality Control Report\n\n"
        md += f"**Total Records:** {report['total_records']}\n"
        md += f"**Flagged Records:** {report['flagged_records']}\n\n"
        
        md += "## Issues Summary\n\n"
        for issue, count in report['issues'].items():
            status = "✅" if count == 0 else "⚠️"
            md += f"- {status} {issue}: {count}\n"
        
        md += "\n## Class Distribution\n\n"
        for label, count in report['class_distribution'].items():
            md += f"- {label}: {count}\n"
        
        md += "\n## Script Distribution\n\n"
        for script, count in report['script_distribution'].items():
            md += f"- {script}: {count}\n"
        
        md += "\n## Cultural Dependency Distribution\n\n"
        for dep, count in report['cultural_dependency_distribution'].items():
            md += f"- {dep}: {count}\n"
        
        md += "\n## Offensive Intensity Distribution\n\n"
        for intensity, count in report['offensive_intensity_distribution'].items():
            md += f"- {intensity}: {count}\n"
        
        md += "\n## Validation Status Distribution\n\n"
        for status, count in report['validation_status_distribution'].items():
            md += f"- {status}: {count}\n"
        
        return md


if __name__ == "__main__":
    dataset_path = Path(__file__).parent / "punjabi_humor_master.csv"
    output_dir = Path(__file__).parent
    
    qc = DatasetQualityControl(dataset_path, output_dir)
    qc.run_all_checks()
    qc.save_flagged_samples()
    report = qc.generate_report()
    
    print("\nQuality Control Summary:")
    print(f"  Total records: {report['total_records']}")
    print(f"  Flagged records: {report['flagged_records']}")
    print(f"  Issues found: {sum(report['issues'].values())}")
