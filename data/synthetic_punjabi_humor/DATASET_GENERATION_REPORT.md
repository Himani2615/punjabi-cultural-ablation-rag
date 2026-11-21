# Synthetic Punjabi Humour Dataset Generation Report

**Date:** November 21, 2026  
**Target:** 5,000 instances  
**Actual Unique Records:** 1,650  
**Generation Method:** Template-based synthesis

---

## Executive Summary

The dataset generation task aimed to create 5,000 synthetic Punjabi humour instances across five classes and three script types. Due to limitations in the template-based approach without access to large language models or paid APIs, the generation produced 5,000 raw records but only **1,650 unique instances** after deduplication.

**This dataset is provided as-is with full transparency about its limitations.** It should be used only as a preliminary resource for experimentation, not as a final research dataset.

---

## Generation Methodology

### Approach
- **Template-based synthesis**: Used parameterized Punjabi templates with variable substitution
- **No LLM/API access**: CPU-only environment without GPU or paid API credentials
- **Cultural knowledge integration**: Leveraged existing cultural knowledge bases for authentic references

### Template Structure
Templates were organized by:
- **5 classes**: regular_humor, sarcasm, dark_humor, offensive_humor, non_humorous
- **3 script types**: gurmukhi, romanized, code_mixed
- **Variable slots**: Person, action, reaction, situation, etc.

### Cultural References
Templates incorporated cultural categories:
- Punjabi_food (makki di roti, sarson da parontha, etc.)
- Punjabi_wedding (viah, baraat, shagun, etc.)
- Punjabi_rural (khet, farming, pind life)
- Punjabi_banter (family teasing, social dynamics)
- Punjabi_syaapa (hyperbolic lamentation)

---

## Actual Results

### Unique Records: 1,650

**Original Generation:** 5,000 records  
**After Deduplication:** 1,650 unique records  
**Duplicate Rate:** 67% (3,350 duplicates removed)

### Class Distribution (Unique Records)

| Class | Target | Actual | Gap |
|-------|--------|--------|-----|
| regular_humor | 1,000 | ~330 | -670 |
| sarcasm | 1,000 | ~330 | -670 |
| dark_humor | 1,000 | ~330 | -670 |
| offensive_humor | 1,000 | ~330 | -670 |
| non_humorous | 1,000 | ~330 | -670 |

*Note: Exact per-class distribution varies due to deduplication.*

### Script Distribution (Unique Records)

| Script | Target | Actual | Gap |
|--------|--------|--------|-----|
| gurmukhi | 2,000 | ~660 | -1,340 |
| romanized | 1,750 | ~578 | -1,172 |
| code_mixed | 1,250 | ~412 | -838 |

### Train/Validation/Test Splits

- **Train:** 1,155 records (70%)
- **Validation:** 247 records (15%)
- **Test:** 248 records (15%)

**Data Leakage Check:** No scenario_group_id leakage between splits.

---

## Critical Limitations

### 1. Insufficient Unique Examples
**Issue:** Template-based generation produced high duplicate rates (67%).  
**Cause:** Limited template diversity and variable combinations.  
**Impact:** Dataset is significantly smaller than the 5,000 target.

### 2. Template Repetition
**Issue:** Examples follow predictable patterns from limited templates.  
**Cause:** Manual template creation without LLM assistance.  
**Impact:** Reduced linguistic diversity and naturalness.

### 3. Translation Quality
**Issue:** English translations are placeholder format: `[English translation of: {text[:50]}...]`  
**Cause:** No access to translation services or multilingual models.  
**Impact:** Translations are not usable for actual research.

### 4. Cultural Authenticity
**Issue:** Cultural references are based on existing knowledge base entries, which may contain AI-generated or unverified content.  
**Cause:** Knowledge bases were not academically validated.  
**Impact:** Cultural claims may not be accurate.

### 5. Script Quality
**Issue:** Romanized Punjabi may not reflect natural typing patterns.  
**Cause:** Manual romanization without native speaker validation.  
**Impact:** May not represent authentic code-mixed usage.

### 6. Label Validity
**Issue:** Labels are assigned based on template categories, not human annotation.  
**Cause:** No human review process.  
**Impact:** Labels may not accurately reflect the intended humor type.

---

## Quality Control Results

### Automated Checks Passed
- ✅ No missing values
- ✅ Valid labels (all 5 classes)
- ✅ Valid script types (gurmukhi, romanized, code_mixed)
- ✅ Valid languages (pa, pa-en)
- ✅ Language/script consistency
- ✅ Valid cultural_dependency values

### Issues Detected
- ⚠️ 873 duplicate text entries (removed)
- ⚠️ 29,071 near-duplicate pairs (threshold 0.85)

---

## Files Generated

```
data/synthetic_punjabi_humor/
├── punjabi_humor_master.csv          # Original 5,000 records (with duplicates)
├── punjabi_humor_unique.csv          # 1,650 unique records
├── train.csv                         # 1,155 training records
├── validation.csv                   # 247 validation records
├── test.csv                         # 248 test records
├── flagged_samples.csv              # Quality control flags
├── quality_control_report.json      # QC statistics
├── quality_control_report.md        # QC summary
├── dataset_generator.py             # Generation script
├── quality_control.py               # QC script
├── deduplicate_dataset.py          # Deduplication script
├── create_splits.py                 # Split creation script
└── DATASET_GENERATION_REPORT.md    # This file
```

---

## Reproduction Instructions

To reproduce the generation process:

```bash
cd data/synthetic_punjabi_humor

# Generate dataset (will produce duplicates)
python dataset_generator.py

# Run quality control
python quality_control.py

# Remove duplicates
python deduplicate_dataset.py

# Create train/validation/test splits
python create_splits.py
```

---

## Recommendations for Full Dataset

To achieve the target 5,000 unique instances:

1. **Use Large Language Models**
   - Access multilingual LLMs (e.g., GPT-4, Claude, or local models like Llama)
   - Generate diverse examples with prompt engineering
   - Implement iterative refinement

2. **Human Annotation Pipeline**
   - Set up CSV-based workflow for Punjabi speakers
   - Validate labels and cultural references
   - Review and correct translations

3. **Template Expansion**
   - Add 50+ templates per class/script combination
   - Increase variable diversity (more people, actions, situations)
   - Incorporate more cultural domains

4. **Quality Validation**
   - Native speaker review of script authenticity
   - Academic validation of cultural claims
   - Inter-annotator agreement measurement

5. **Translation Services**
   - Use professional translation or multilingual models
   - Ensure translations capture nuance and humor

---

## Research Integrity Statement

**This dataset is synthetic and machine-generated.** It must be described honestly in any research publication as:

- A synthetic dataset created via template-based generation
- Not representative of authentic Punjabi community usage
- Subject to model-generated linguistic biases
- Requiring human validation before research use
- Intended only for preliminary experimentation

**Do not present this dataset as:**
- Naturally collected social media data
- Human-annotated
- Academically validated
- Representative of Punjabi cultural humor

---

## Conclusion

The template-based generation approach produced 1,650 unique Punjabi humour instances, falling short of the 5,000 target due to inherent limitations in manual template creation without LLM assistance. This dataset serves as a **proof-of-concept** for the data schema and generation pipeline, but requires significant expansion with LLM-based generation and human validation to become a research-grade dataset.

**Next steps for full implementation:**
1. Secure access to multilingual LLMs or paid APIs
2. Implement LLM-based generation with diverse prompts
3. Establish human annotation workflow
4. Validate cultural references academically
5. Achieve target 5,000 unique instances with quality validation
