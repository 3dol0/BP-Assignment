#!/usr/bin/env python3
"""
Bioinformatics Programming - Practical Assignment Solution
Student: 3dol0
Date: 2026-05-16

This script implements the complete bioinformatics analysis pipeline.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from Bio import SeqIO
from sklearn.impute import KNNImputer
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PART 1 — SEQUENCE PARSING
# ============================================================================

def calculate_gc_content(sequence):
    """Calculate GC content percentage for a DNA sequence."""
    sequence = str(sequence).upper()
    if len(sequence) == 0:
        return 0
    gc_count = sequence.count('G') + sequence.count('C')
    return (gc_count / len(sequence)) * 100


def parse_fasta(fasta_file):
    """Parse FASTA file and extract sequence information."""
    sequences_data = []
    
    for record in SeqIO.parse(fasta_file, "fasta"):
        seq_id = record.id
        sequence = str(record.seq)
        length = len(sequence)
        gc_content = calculate_gc_content(sequence)
        first_20 = sequence[:20]
        
        sequences_data.append({
            'ID': seq_id,
            'Length': length,
            'GC_Content_%': round(gc_content, 2),
            'First_20_bases': first_20
        })
    
    return pd.DataFrame(sequences_data)


# Task 1.1 — FASTA Parsing
print("\n" + "="*70)
print("TASK 1.1: FASTA PARSING")
print("="*70)

fasta_df = parse_fasta('sample_sequences.fasta')
print("\nFASTA Summary:")
print(fasta_df.to_string(index=False))
print(f"\nTotal sequences parsed: {len(fasta_df)}")

# Save to CSV
fasta_df.to_csv('fasta_summary.csv', index=False)
print("✓ Results saved to fasta_summary.csv")


# ============================================================================
# Task 1.2 — FASTQ Inspection
# ============================================================================

def parse_fastq(fastq_file):
    """Parse FASTQ file and extract quality information."""
    reads_data = []
    
    for record in SeqIO.parse(fastq_file, "fastq"):
        read_id = record.id
        sequence = str(record.seq)
        qualities = record.letter_annotations["phred_quality"]
        
        read_length = len(sequence)
        avg_quality = np.mean(qualities)
        min_quality = np.min(qualities)
        max_quality = np.max(qualities)
        
        reads_data.append({
            'Read_ID': read_id,
            'Length': read_length,
            'Avg_Quality': avg_quality,
            'Min_Quality': min_quality,
            'Max_Quality': max_quality,
            'Qualities': qualities
        })
    
    return pd.DataFrame(reads_data)


print("\n" + "="*70)
print("TASK 1.2: FASTQ INSPECTION")
print("="*70)

fastq_df = parse_fastq('sample_reads.fastq')

print("\nFASTQ SUMMARY STATISTICS")
print("-"*70)
print(f"Total number of reads: {len(fastq_df)}")
print(f"Minimum read length: {fastq_df['Length'].min()} bases")
print(f"Maximum read length: {fastq_df['Length'].max()} bases")
print(f"Average read length: {fastq_df['Length'].mean():.2f} bases")

# Get all quality scores
all_qualities = []
for qualities_list in fastq_df['Qualities']:
    all_qualities.extend(qualities_list)

print("\nQuality Score Statistics:")
print("-"*70)
print(f"Overall minimum Phred score: {min(all_qualities)}")
print(f"Overall maximum Phred score: {max(all_qualities)}")
print(f"Overall average Phred score: {np.mean(all_qualities):.2f}")

print(f"\nAverage quality score per read:")
print("-"*70)
quality_table = fastq_df[['Read_ID', 'Length', 'Avg_Quality']].copy()
print(quality_table.to_string(index=False))


# ============================================================================
# PART 2 — QUALITY CONTROL AND PREPROCESSING
# ============================================================================

# Task 2.1 — Read Filtering
print("\n" + "="*70)
print("TASK 2.1: READ FILTERING")
print("="*70)

total_reads_before = len(fastq_df)

# Apply filters: Average Phred quality >= 20 AND Read length >= 50
filtered_df = fastq_df[
    (fastq_df['Avg_Quality'] >= 20) & (fastq_df['Length'] >= 50)
].copy()

total_reads_after = len(filtered_df)
removed_reads = total_reads_before - total_reads_after

print(f"\nFiltering Criteria:")
print(f"  - Average Phred quality score >= 20")
print(f"  - Read length >= 50 bases")
print(f"\nResults:")
print(f"  - Total reads before filtering: {total_reads_before}")
print(f"  - Total reads after filtering: {total_reads_after}")
print(f"  - Reads removed: {removed_reads}")
print(f"  - Retention rate: {(total_reads_after/total_reads_before)*100:.1f}%")

# Show details of removed reads
removed_mask = ~((fastq_df['Avg_Quality'] >= 20) & (fastq_df['Length'] >= 50))
removed_details = fastq_df[removed_mask][['Read_ID', 'Length', 'Avg_Quality']]

if len(removed_details) > 0:
    print(f"\nDetails of removed reads:")
    print(removed_details.to_string(index=False))


# Task 2.2 — 3′ End Trimming
print("\n" + "="*70)
print("TASK 2.2: 3' END TRIMMING")
print("="*70)


def trim_3_end(sequence, qualities, quality_threshold=20):
    """Trim bases from 3' end if Phred quality score falls below threshold."""
    # Find the last position where quality >= threshold
    trim_pos = len(sequence)
    
    for i in range(len(qualities) - 1, -1, -1):
        if qualities[i] < quality_threshold:
            trim_pos = i
        else:
            break
    
    trimmed_sequence = sequence[:trim_pos]
    trimmed_qualities = qualities[:trim_pos]
    
    return trimmed_sequence, trimmed_qualities


trimmed_data = []
for idx, row in filtered_df.iterrows():
    read_id = row['Read_ID']
    # Find the original sequence in FASTQ
    for record in SeqIO.parse('sample_reads.fastq', "fastq"):
        if record.id == read_id:
            sequence = str(record.seq)
            qualities = record.letter_annotations["phred_quality"]
            trimmed_seq, trimmed_qual = trim_3_end(sequence, qualities)
            trimmed_data.append({
                'Read_ID': read_id,
                'Length_Before': len(sequence),
                'Length_After': len(trimmed_seq),
                'Bases_Trimmed': len(sequence) - len(trimmed_seq)
            })
            break

trimmed_df = pd.DataFrame(trimmed_data)

print(f"\nTrimming Results:")
print(f"  Quality threshold: 20")
print(f"  Number of reads trimmed: {len(trimmed_df)}")
print(f"\nLength Statistics:")
print(f"  Average read length BEFORE trimming: {trimmed_df['Length_Before'].mean():.2f} bases")
print(f"  Average read length AFTER trimming: {trimmed_df['Length_After'].mean():.2f} bases")
print(f"  Average bases trimmed per read: {trimmed_df['Bases_Trimmed'].mean():.2f}")
print(f"  Total bases removed: {trimmed_df['Bases_Trimmed'].sum()}")

print(f"\nDetailed Trimming Report (first 10 reads):")
print(trimmed_df.head(10).to_string(index=False))


# Task 2.3 — Missing Value Imputation
print("\n" + "="*70)
print("TASK 2.3: MISSING VALUE IMPUTATION")
print("="*70)

# Load expression matrix
expr_df = pd.read_csv('expression_matrix.csv', index_col=0)

print(f"\nExpression Matrix Dimensions: {expr_df.shape}")
print(f"  Genes: {expr_df.shape[0]}")
print(f"  Samples: {expr_df.shape[1]}")

# Count missing values before imputation
missing_before = expr_df.isna().sum().sum()
print(f"\nMissing Values BEFORE Imputation:")
print(f"  Total missing values: {missing_before}")
print(f"  Percentage of data missing: {(missing_before / (expr_df.shape[0] * expr_df.shape[1])) * 100:.2f}%")

if missing_before > 0:
    print(f"\n  Missing values per sample:")
    missing_per_col = expr_df.isna().sum()
    print(missing_per_col.to_string())

# Apply KNN Imputation
if missing_before > 0:
    imputer = KNNImputer(n_neighbors=5, weights='distance')
    expr_imputed_array = imputer.fit_transform(expr_df)
    expr_imputed_df = pd.DataFrame(expr_imputed_array, 
                                    index=expr_df.index, 
                                    columns=expr_df.columns)
    
    # Count missing values after imputation
    missing_after = expr_imputed_df.isna().sum().sum()
    
    print(f"\nMissing Values AFTER Imputation:")
    print(f"  Total missing values: {missing_after}")
    print(f"  Percentage of data missing: {(missing_after / (expr_imputed_df.shape[0] * expr_imputed_df.shape[1])) * 100:.2f}%")
    
    print(f"\nImputation Summary:")
    print(f"  Imputation method: KNN (k=5, distance-weighted)")
    print(f"  Values imputed: {missing_before - missing_after}")
    
    # Save imputed data
    expr_imputed_df.to_csv('expression_matrix_imputed.csv')
    print(f"\n✓ Imputed expression matrix saved to expression_matrix_imputed.csv")
    
    # Show sample of imputed data
    print(f"\nSample of imputed data (first 5 genes, all samples):")
    print(expr_imputed_df.head().to_string())
else:
    print("\n⚠ No missing values found in expression matrix!")


# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*70)
print("ASSIGNMENT COMPLETION SUMMARY")
print("="*70)

print("\n✓ PART 1 - SEQUENCE PARSING:")
print(f"  ✓ Task 1.1: FASTA parsed ({len(fasta_df)} sequences)")
print(f"             Results saved to: fasta_summary.csv")
print(f"  ✓ Task 1.2: FASTQ inspection ({len(fastq_df)} reads analyzed)")

print("\n✓ PART 2 - QUALITY CONTROL & PREPROCESSING:")
print(f"  ✓ Task 2.1: Read filtering ({removed_reads} reads removed)")
print(f"  ✓ Task 2.2: 3' end trimming ({len(trimmed_df)} reads trimmed)")
if missing_before > 0:
    print(f"  ✓ Task 2.3: Missing value imputation ({missing_before} values imputed)")
    print(f"             Results saved to: expression_matrix_imputed.csv")
else:
    print(f"  ✓ Task 2.3: Missing value imputation (no missing values)")

print("\n" + "="*70)
print("All required files generated:")
print("  - fasta_summary.csv")
if missing_before > 0:
    print("  - expression_matrix_imputed.csv")
print("="*70)
