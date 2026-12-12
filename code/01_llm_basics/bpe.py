from collections import Counter

def train_bpe(text: str, num_merges: int):
    """Learn BPE merges over UTF-8 bytes, the way GPT-style tokenizers do."""
    ids = list(text.encode("utf-8"))          # start from 256 byte tokens
    merges = {}                               # (a, b) -> new token id
    for new_id in range(256, 256 + num_merges):
        pairs = Counter(zip(ids, ids[1:]))
        if not pairs:
            break
        best = max(pairs, key=pairs.get)      # most frequent adjacent pair
        merges[best] = new_id
        out, i = [], 0
        while i < len(ids):                   # replace every occurrence
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best:
                out.append(new_id); i += 2
            else:
                out.append(ids[i]); i += 1
        ids = out
    return merges, ids

text = "low lower lowest newer newest " * 20
merges, ids = train_bpe(text, num_merges=10)
print(f"bytes: {len(text.encode())}, tokens after 10 merges: {len(ids)}")
print("first merges:", list(merges.items())[:3])
