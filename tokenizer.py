import regex
import time

GPT2_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

def get_stats(ids,counts=None):
    counts={} if counts is None else counts

    for i in range(len(ids)-1):
        pair=(ids[i],ids[i+1])
        counts[pair]=counts.get(pair,0)+1
    return counts


def merge(ids,pair,new_id):
    new_ids=[]
    i=0

    while i<len(ids):
        if i<len(ids)-1 and (ids[i] ,ids[i+1])==pair:
            new_ids.append(new_id)
            i+=2
        else :
            new_ids.append(ids[i])
            i+=1
    return new_ids


def train(text, vocab_size):
    chunks = regex.findall(GPT2_PATTERN, text)
    ids_chunks = [list(c.encode("utf-8")) for c in chunks]
    original_len = sum(len(c) for c in ids_chunks)
    merges = {}

    for i in range(vocab_size - 256):
        stats = {}
        for chunk_ids in ids_chunks:
            get_stats(chunk_ids, stats)       # counts add up across all chunks
        if not stats:
            break
        pair = max(stats, key=stats.get)
        new_id = 256 + i
        ids_chunks = [merge(c, pair, new_id) for c in ids_chunks]
        merges[pair] = new_id

    final_len = sum(len(c) for c in ids_chunks)
    return merges, original_len / final_len

def build_vocab(merges):
    vocab={i:bytes([i]) for i in range(256)}
    for(p0,p1),new_id in merges.items():
        vocab[new_id]=vocab[p0]+vocab[p1]
    return vocab

def decode(ids,vocab):
    raw=b"".join([vocab[i] for i in ids])
    text=raw.decode("utf-8",errors="replace")
    return text

def encode_chunk(text,merges):
    ids=list(text.encode("utf-8"))

    while len(ids)>=2:
        stats=get_stats(ids)
        pair=min(stats,key=lambda p:merges.get(p,float("inf")))
        if pair not in merges:
            break
        new_id=merges[pair]
        ids=merge(ids,pair,new_id)
    return ids


def encode(text, merges):
    ids = []
    for chunk in regex.findall(GPT2_PATTERN, text):
        ids.extend(encode_chunk(chunk, merges))
    return ids


if __name__ == "__main__":
    text = open("data/train.txt", encoding="utf-8").read()
    #text = text[:200_000]     #      remove this line to use the whole file
    print("characters:", len(text))
    print("bytes     :", len(text.encode("utf-8")))

    start = time.time()
    vocab_size = 1000
    merges, ratio = train(text, vocab_size)
    print(f"\ntraining took {time.time() - start:.1f}s")
    print("number of merges:", len(merges))
    print("compression ratio:", round(ratio, 2))

    vocab = build_vocab(merges)
    print("vocab size:", len(vocab))

    print("\nLEARNED TOKENS")
    for pair, new_id in merges.items():
        print(f"{new_id}: {pair[0]} + {pair[1]}  ->  {vocab[new_id]}")
