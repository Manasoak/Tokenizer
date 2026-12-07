import time

def get_stats(ids):
    counts={}

    for i in range(len(ids)-1):
        pair=(ids[i],ids[i+1])
        if pair not in counts:
            counts[pair]=1
        else:
            counts[pair]+=1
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


def train(text,vocab_size):
    ids=list(text.encode("utf-8"))
    original_len=len(ids)
    num_merges=vocab_size-256
    merges={}

    for i in range(num_merges):
        stats=get_stats(ids)
        pair=max(stats,key=stats.get)
        new_id=256+i
        ids=merge(ids,pair,new_id)
        merges[pair]=new_id

    ratio=original_len/len(ids)
    return merges,ratio

def build_vocab(merges):
    vocab={i:bytes([i]) for i in range(256)}
    for(p0,p1),new_id in merges.items():
        vocab[new_id]=vocab[p0]+vocab[p1]
    return vocab

def decode(ids,vocab):
    raw=b"".join([vocab[i] for i in ids])
    text=raw.decode("utf-8",errors="replace")
    return text

def encode(text,merges):
    ids=list(text.encode("utf-8"))

    while len(ids)>=2:
        stats=get_stats(ids)
        pair=min(stats,key=lambda p:merges.get(p,float("inf")))
        if pair not in merges:
            break
        new_id=merges[pair]
        ids=merge(ids,pair,new_id)
    return ids


if __name__ == "__main__":
    text = open("data/train.txt", encoding="utf-8").read()
    print("characters:", len(text))
    print("bytes     :", len(text.encode("utf-8")))

    start = time.time()
    vocab_size = 500
    merges, ratio = train(text, vocab_size)
    print(f"\ntraining took {time.time() - start:.1f}s")
    print("number of merges:", len(merges))
    print("compression ratio:", round(ratio, 2))

    vocab = build_vocab(merges)
    print("vocab size:", len(vocab))

    print("\nLEARNED TOKENS")
    for pair, new_id in merges.items():
        print(f"{new_id}: {pair[0]} + {pair[1]}  ->  {vocab[new_id]}")
