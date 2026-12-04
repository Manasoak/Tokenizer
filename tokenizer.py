ids=[1, 2, 3, 1, 2,6,7,8,2]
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


