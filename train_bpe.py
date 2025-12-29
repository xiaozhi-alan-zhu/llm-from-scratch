import os
import regex
from collections import Counter
from typing import BinaryIO, Iterable, Iterator
from tqdm import tqdm

# GPT-2 style pre-tokenization pattern
GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)
        while True:
            mini_chunk = file.read(mini_chunk_size)
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))


def load_text_chunks(file: BinaryIO, boundaries: list[int]) -> Iterator[str]:
    """
    Yield text chunks from file based on pre-computed boundaries.
    Each chunk is decoded to UTF-8 string for pre-tokenization.
    """
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        file.seek(start)
        chunk_bytes = file.read(end - start)
        yield chunk_bytes.decode("utf-8", errors="ignore")


def pretokenize_text(text: str, special_tokens: list[str] | None = None) -> Iterator[str]:
    """
    Pre-tokenize text using GPT-2 regex pattern.
    Handles special tokens by atomic splitting (they become delimiters).
    """
    pattern = regex.compile(GPT2_PAT)
    
    if not special_tokens:
        yield from pattern.findall(text)
        return
    
    # Build regex to split on special tokens (using capturing group to preserve them)
    escaped = [regex.escape(t) for t in sorted(special_tokens, key=len, reverse=True)]
    special_pattern = regex.compile("(" + "|".join(escaped) + ")")
    special_set = set(special_tokens)
    
    # Split text on special tokens, then apply GPT-2 regex to non-special parts
    parts = special_pattern.split(text)
    for part in parts:
        if not part:
            continue
        if part in special_set:
            # Special tokens are delimiters - skip them during BPE training
            continue
        yield from pattern.findall(part)


def _process_chunk(args: tuple) -> Counter[bytes]:
    """
    Worker function for multiprocessing.
    Processes a single chunk and returns pre-token counts.
    """
    input_path, start, end, special_tokens = args
    token_counts: Counter[bytes] = Counter()
    
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)
        chunk_text = chunk_bytes.decode("utf-8", errors="ignore")
        
        for pretoken in pretokenize_text(chunk_text, special_tokens):
            token_counts[pretoken.encode("utf-8")] += 1
    
    return token_counts


def pre_tokenization(
    input_path: str,
    boundaries: list[int],
    special_tokens: list[str] | None = None,
    num_workers: int | None = None
) -> Counter[bytes]:
    """
    Process file chunks in parallel and count pre-tokens.
    Returns a Counter mapping each pre-token (as bytes) to its frequency.
    
    Args:
        input_path: Path to the input file
        boundaries: List of byte offsets for chunk boundaries
        special_tokens: List of special tokens to use as delimiters
        num_workers: Number of worker processes (default: cpu_count)
    """
    from multiprocessing import Pool
    
    if num_workers is None:
        num_workers = os.cpu_count() or 4
    
    # Prepare arguments for each chunk
    chunk_args = [
        (input_path, start, end, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]
    
    # Process chunks in parallel
    if len(chunk_args) == 1 or num_workers == 1:
        # Single chunk or single worker - no need for multiprocessing
        total_counts: Counter[bytes] = Counter()
        for args in chunk_args:
            total_counts.update(_process_chunk(args))
    else:
        with Pool(processes=min(num_workers, len(chunk_args))) as pool:
            chunk_counts = pool.map(_process_chunk, chunk_args)
        
        # Merge all counters
        total_counts = Counter()
        for counts in chunk_counts:
            total_counts.update(counts)
    
    return total_counts


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a byte-level BPE tokenizer.
    
    Returns:
        vocab: dict mapping token ID to bytes
        merges: list of merge operations as (bytes, bytes) tuples
    """
    # Determine split token - use first special token or newline
    split_token = special_tokens[0].encode("utf-8") if special_tokens else b"\n"
    
    # Find chunk boundaries (need file open for seeking)
    with open(input_path, "rb") as file:
        num_chunks = os.cpu_count() or 4
        boundaries = find_chunk_boundaries(file, num_chunks, split_token)
    
    # Count pre-tokens across all chunks (uses multiprocessing)
    pre_token_counts = pre_tokenization(input_path, boundaries, special_tokens)
    
    # Initialize vocabulary: special tokens + 256 base bytes
    vocab: dict[int, bytes] = {}
    idx = 0
    
    # Add special tokens first (lowest IDs)
    for token in special_tokens:
        vocab[idx] = token.encode("utf-8")
        idx += 1
    
    # Add all 256 possible byte values
    for b in range(256):
        vocab[idx] = bytes([b])
        idx += 1
    
    merges: list[tuple[bytes, bytes]] = []
    # Convert pre_token_counts to splits format: each pretoken becomes a tuple of single-byte bytes
    # Format: { (b'h', b'e', b'l', b'l', b'o'): count }
    splits: dict[tuple[bytes, ...], int] = {}
    for pretoken, count in pre_token_counts.items():
        split = tuple(bytes([b]) for b in pretoken)
        splits[split] = splits.get(split, 0) + count
    
    # This is the core BPE algorithm that iteratively merges the most frequent pairs
    num_merges_needed = vocab_size - len(vocab)
    
    # Calculate total bytes for throughput tracking
    total_bytes = sum(len(b''.join(split)) * count for split, count in splits.items())
    bytes_per_merge = total_bytes / num_merges_needed if num_merges_needed > 0 else 0
    bytes_processed = 0
    
    pbar = tqdm(total=num_merges_needed, desc="BPE Merges", unit="merge")
    import time as time_module
    start_merge_time = time_module.time()
    
    while len(vocab) < vocab_size:
        # Count adjacent pairs across all splits
        pair_freq: dict[tuple[bytes, bytes], int] = {}
        for split, count in splits.items():
            if len(split) < 2:
                continue
            for i in range(len(split) - 1):
                pair = (split[i], split[i + 1])
                pair_freq[pair] = pair_freq.get(pair, 0) + count
        
        # No more pairs to merge
        if not pair_freq:
            break
        
        # Find most frequent pair, with lexicographic max as tie-breaker
        max_count = max(pair_freq.values())
        max_count_pairs = [pair for pair, count in pair_freq.items() if count == max_count]
        best_pair = max(max_count_pairs)  # max for lexicographically greater
        
        # Add the merge
        merged_token = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        vocab[idx] = merged_token
        idx += 1
        
        # Update progress with bytes/sec
        bytes_processed += bytes_per_merge
        elapsed = time_module.time() - start_merge_time
        bytes_per_sec = bytes_processed / elapsed if elapsed > 0 else 0
        pbar.update(1)
        pbar.set_postfix({
            "vocab": len(vocab), 
            "MB/s": f"{bytes_per_sec / 1e6:.1f}",
            "token": merged_token[:10]
        })
        
        # Apply the merge to all splits
        new_splits: dict[tuple[bytes, ...], int] = {}
        for split, count in splits.items():
            new_split = []
            i = 0
            while i < len(split):
                if i < len(split) - 1 and split[i] == best_pair[0] and split[i + 1] == best_pair[1]:
                    new_split.append(merged_token)
                    i += 2
                else:
                    new_split.append(split[i])
                    i += 1
            new_split_tuple = tuple(new_split)
            new_splits[new_split_tuple] = new_splits.get(new_split_tuple, 0) + count
        
        splits = new_splits
    
    pbar.close()
    return vocab, merges


if __name__ == "__main__":
    import pickle
    import time
    
    # Use script-relative paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    input_path = os.path.join(project_root, "data", "TinyStoriesV2-GPT4-train.txt")
    output_dir = os.path.join(project_root, "data")
    special_token = "<" + "|endoftext|" + ">"
    
    print("Training BPE tokenizer...")
    start_time = time.time()
    vocab, merges = train_bpe(input_path, 10000, [special_token])
    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed:.2f} seconds")
    print(f"Vocab size: {len(vocab)}, Merges: {len(merges)}")
    
    # Save vocab
    vocab_path = os.path.join(output_dir, "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    print(f"Saved vocab to {vocab_path}")
    
    # Save merges
    merges_path = os.path.join(output_dir, "merges.pkl")
    with open(merges_path, "wb") as f:
        pickle.dump(merges, f)
    print(f"Saved merges to {merges_path}")
