import pandas as pd
from datasets import Dataset, concatenate_datasets
import os

print("📂 Loading datasets...")

# First, let's check the column names
print("Checking English-Nepali file structure...")
ne_sample = pd.read_csv("data/English_Nepali.csv.csv", nrows=5)
print("English-Nepali columns:", ne_sample.columns.tolist())
print("Sample data:", ne_sample.head(2))

print("\nChecking Sinhala-English file structure...")
si_sample = pd.read_csv("data/Sinhala_English.csv.csv", nrows=5)
print("Sinhala-English columns:", si_sample.columns.tolist())
print("Sample data:", si_sample.head(2))

# Load English-Nepali data in chunks to avoid memory issues
print("\n📂 Loading English-Nepali data in chunks...")
chunk_size = 10000
ne_chunks = []
chunk_count = 0

try:
    for chunk in pd.read_csv("data/English_Nepali.csv.csv", chunksize=chunk_size):
        # Clean the chunk
        chunk = chunk.dropna()
        if len(chunk) > 0:
            # Use actual column names from the file
            chunk = chunk.rename(columns={'English': 'en', 'Nepali': 'src'})
            chunk['lang'] = 'ne'
            ne_chunks.append(chunk)
            chunk_count += 1
            
            # Limit to first 50k rows to avoid memory issues
            if chunk_count >= 5:  # 5 chunks * 10k = 50k rows max
                print(f"Processed {chunk_count} chunks (max 50k rows) from English-Nepali")
                break
                
        if chunk_count % 10 == 0:
            print(f"Processed {chunk_count} chunks...")
    
    # Combine all chunks
    if ne_chunks:
        ne_df = pd.concat(ne_chunks, ignore_index=True)
        print(f"✅ English-Nepali data loaded: {len(ne_df)} rows")
    else:
        print("❌ No valid English-Nepali data found")
        ne_df = pd.DataFrame()

except Exception as e:
    print(f"❌ Error loading English-Nepali data: {e}")
    ne_df = pd.DataFrame()

# Load Sinhala-English data (much smaller file)
print("\n📂 Loading Sinhala-English data...")
try:
    si_df = pd.read_csv("data/Sinhala_English.csv.csv").dropna()
    # Use the first English and Sinhala columns
    if 'English Human 1' in si_df.columns and 'Sinhala Human 1' in si_df.columns:
        si_df = si_df.rename(columns={'English Human 1': 'en', 'Sinhala Human 1': 'src'})
    else:
        # Try other possible column names
        english_cols = [col for col in si_df.columns if 'english' in col.lower()]
        sinhala_cols = [col for col in si_df.columns if 'sinhala' in col.lower()]
        if english_cols and sinhala_cols:
            si_df = si_df.rename(columns={english_cols[0]: 'en', sinhala_cols[0]: 'src'})
    
    si_df['lang'] = 'si'
    # Keep only the columns we need
    si_df = si_df[['en', 'src', 'lang']]
    print(f"✅ Sinhala-English data loaded: {len(si_df)} rows")
except Exception as e:
    print(f"❌ Error loading Sinhala-English data: {e}")
    si_df = pd.DataFrame()

# Merge both datasets
print("\n🔄 Combining datasets...")
dfs_to_combine = []
if not ne_df.empty:
    dfs_to_combine.append(ne_df)
if not si_df.empty:
    dfs_to_combine.append(si_df)

if dfs_to_combine:
    combined = pd.concat(dfs_to_combine, ignore_index=True)
    print(f"✅ Combined dataset: {len(combined)} rows")
    
    # Convert to HuggingFace Dataset
    print("\n🔄 Converting to HuggingFace Dataset...")
    try:
        dataset = Dataset.from_pandas(combined)
        
        # Train/test split
        dataset = dataset.train_test_split(test_size=0.1)
        
        # Create directory if it doesn't exist
        os.makedirs("data", exist_ok=True)
        
        # Save
        dataset.save_to_disk("data/multilingual_dataset")
        
        print("✅ Combined dataset saved at 'data/multilingual_dataset'")
        print(f"📊 Train: {len(dataset['train'])} samples")
        print(f"📊 Test: {len(dataset['test'])} samples")
        print("📋 Sample data:")
        print(dataset['train'][0])
        
    except Exception as e:
        print(f"❌ Error creating HuggingFace dataset: {e}")
        print("💾 Saving as CSV instead...")
        combined.to_csv("data/multilingual_dataset.csv", index=False)
        print("✅ Dataset saved as CSV at 'data/multilingual_dataset.csv'")
        
else:
    print("❌ No valid data found to combine")
