# Dataset Audit Report

**Date:** November 21, 2026  
**Dataset:** punjabi_humor_unique.csv  
**Total Records:** 1,650

---

## Executive Summary

The existing 1,650 unique records have significant quality issues that prevent them from serving as a research-grade dataset:

- **100% placeholder translations** - No actual English translations
- **High near-duplicate rate** - 179 clusters with >3 similar records
- **Class imbalance** - regular_humor dominates (653), dark_humor minimal (123)
- **Repetitive structures** - Limited template diversity

**Recommendation:** Use only the best records as seed examples. Generate 3,350+ new diverse instances using LLM-based generation.

---

## Class Distribution

| Class | Count | Target (1,000) | Gap |
|-------|-------|----------------|-----|
| regular_humor | 653 | 1,000 | -347 |
| sarcasm | 494 | 1,000 | -506 |
| non_humorous | 214 | 1,000 | -786 |
| offensive_humor | 166 | 1,000 | -834 |
| dark_humor | 123 | 1,000 | -877 |

**Total Gap:** 3,350 records needed

---

## Script Distribution

| Script | Count | Target | Gap |
|--------|-------|--------|-----|
| gurmukhi | 597 | 2,000 | -1,403 |
| romanized | 575 | 1,750 | -1,175 |
| code_mixed | 478 | 1,250 | -772 |

---

## Critical Issues

### 1. Placeholder Translations
- **Status:** 100% of records (1,650) have placeholder translations
- **Pattern:** `[English translation of: {text[:50]}...]`
- **Impact:** Translations are unusable for research
- **Required Action:** All translations need regeneration

### 2. Near-Duplicates
- **Clusters found:** 370 near-duplicate clusters (threshold 0.85)
- **Large clusters:** 179 clusters with >3 records
- **Max cluster size:** 17 records
- **Impact:** Reduces effective diversity
- **Required Action:** Deduplicate or regenerate

### 3. Repetitive Structures
- **Top repetitive starts:**
  - 'ਵਾਹ ਜੀ ਇਹ ਪਲਾਨ, ਕਿੰਨ...': 18 records
  - 'eh banda taan bahut ...': 16 records
  - 'Wah ji eh vichar, ki...': 15 records
- **Impact:** Predictable patterns reduce diversity
- **Required Action:** Expand template library

### 4. Cultural Categories
| Category | Count |
|----------|-------|
| none | 978 |
| Punjabi_banter | 335 |
| Punjabi_food | 149 |
| Punjabi_syaapa | 82 |
| Punjabi_wedding | 46 |
| Punjabi_rural | 36 |
| Indian_student_life | 24 |

**Issue:** 59% have no cultural dependency, limiting cultural grounding value.

---

## Scenario Diversity

- **Unique scenarios:** 1,650 (one per record)
- **High-frequency scenarios:** 0 (none >5 records)
- **Assessment:** Scenario diversity is adequate after deduplication

---

## Validation Status

- **machine_generated:** 1,650 (100%)
- **human_validated:** 0
- **automatically_checked:** 0

**Issue:** No human validation or automated quality checks passed.

---

## Text Length Distribution

- **Mean:** 45.6 characters
- **Median:** 46 characters
- **Min:** 12 characters
- **Max:** 89 characters

**Assessment:** Length distribution is reasonable.

---

## Offensive Intensity

| Intensity | Count |
|------------|-------|
| none | 1,484 |
| mild | 166 |

**Issue:** Only offensive_humor records have intensity marked; other classes default to 'none'.

---

## Recommendations

### Immediate Actions

1. **Keep best records:** Retain ~500-800 highest-quality unique records as seed examples
2. **Regenerate translations:** Use LLM to produce actual English translations
3. **Deduplicate aggressively:** Remove near-duplicates to ensure genuine diversity
4. **Expand generation:** Use LLM-based generation to reach 5,000 target

### Generation Strategy

Given the audit findings, the recommended approach is:

1. **Use Free LLM API** (e.g., Free.ai, Google AI Studio, Groq)
   - 30,000 tokens/day available (Free.ai)
   - No credit card required
   - Supports 99 languages including Punjabi

2. **Generate with diverse prompts**
   - Scenario-based generation (not template-based)
   - Cultural domain variety
   - Linguistic structure diversity
   - Script-specific generation

3. **Quality control**
   - Semantic similarity clustering
   - Duplicate detection
   - Translation validation
   - Cultural reference verification

### Public Dataset Integration

Potential sources identified:
- **IMUSA @ FIRE 2026**: 3,000 Punjabi memes with sarcasm labels
- **PunjSarc**: 5,427 Punjabi text (sarcastic/non-sarcastic only)
- **Punjabi Sentiment**: Binary sentiment (not humor classification)

**Assessment:** Public datasets have incompatible schemas (binary labels, not 5-class humor taxonomy). Can only use as supplementary data with clear provenance tracking.

---

## Conclusion

The existing 1,650 records provide a foundation but require significant expansion and quality improvement. The most viable path to 5,000 high-quality records is **LLM-based generation using free APIs**, combined with aggressive deduplication and quality control.
