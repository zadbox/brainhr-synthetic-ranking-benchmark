"""Verify identities, exact texts and word five-gram near-duplicates across both frozen splits."""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from generate import ROOT, offer_text


def fivegrams(text):
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC",text).casefold())
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


def compare(a,b):
    index=defaultdict(list)
    left=[fivegrams(t) for t in a]
    for i, doc in enumerate(left):
        for gram in doc:
            index[gram].append(i)
    high=0
    maximum=0.
    for doc in map(fivegrams,b):
        for i,common in Counter(i for gram in doc for i in index.get(gram,())).items():
            sim=common/(len(doc)+len(left[i])-common)
            high+=sim>=0.80
            maximum=max(maximum,sim)
    return dict(max_jaccard=maximum,pairs_ge_080=high,exact_text_overlaps=len(set(a)&set(b)))


def main():
    samples=[]
    for name in ("calibration","evaluation"):
        missions=[json.loads(s) for s in (ROOT/"dataset"/(name+".jsonl")).read_text().splitlines()]
        people=[c for m in missions for c in m["candidates"]]
        samples.append(dict(candidate={c["candidate_id"] for c in people},template={c["template_id"] for c in people},
                            mission={m["mission_id"] for m in missions},offer={m["offer"]["offer_id"] for m in missions},
                            cv_text=[c["cv_text"] for c in people],offer_text=[offer_text(m["offer"]) for m in missions]))
    a,b=samples
    res={k+"_id_overlap":len(a[k]&b[k]) for k in ("candidate","template","mission","offer")}
    res.update({k:compare(a[k],b[k]) for k in ("cv_text","offer_text")})
    assert res==json.loads((ROOT/"results/leakage.json").read_text())
    print(json.dumps(res,indent=2))


if __name__=="__main__":
    main()
