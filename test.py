import json
import numpy as np


def load_model(path="word2vec_model.json"):
    with open(path, "r") as f:
        model = json.load(f)
    vocab = model["vocab"]
    idx_to_word = model["idx_to_word"]
    embeddings = np.array(model["embeddings"])
    return vocab, idx_to_word, embeddings


def cosine_similarity(vec_a, vec_b):
    dot = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def test_pair(word1, word2, vocab, embeddings):
    if word1 not in vocab:
        return None, f"'{word1}' not in vocabulary"
    if word2 not in vocab:
        return None, f"'{word2}' not in vocabulary"
    vec1 = embeddings[vocab[word1]]
    vec2 = embeddings[vocab[word2]]
    sim = cosine_similarity(vec1, vec2)
    return sim, None


if __name__ == "__main__":
    vocab, idx_to_word, embeddings = load_model()
    print(f"Vocabulary size: {len(vocab)}")
    print()

    # high similarity pairs - characters/concepts that appear closely together
    high_pairs = [
        ("terminator", "machine"),
        ("sarah", "connor"),
        ("john", "connor"),
        ("sarah", "john"),
        ("future", "time"),
        ("gun", "weapon"),
        ("skynet", "terminator"),
        ("kyle", "reese"),
        ("kill", "die"),
        ("fight", "war"),
        ("nuclear", "war"),
        ("police", "car"),
        ("mother", "son"),
        ("run", "escape"),
        ("metal", "steel"),
    ]


    # low similarity - words that should not be strongly related
    low_pairs = [
        ("terminator", "love"),
        ("gun", "phone"),
        ("skynet", "dog"),
        ("sarah", "building"),
        ("future", "door"),
        ("metal", "dream"),
        ("night", "computer"),
        ("truck", "child"),
        ("phone", "night"),
        ("window","dream"),
    ]

    categories = [
        ("HIGH expected similarity:", high_pairs),
        ("LOW expected similarity:", low_pairs),
    ]

    for label, pairs in categories:
        print(f"{label}")
        sims = []
        for w1, w2 in pairs:
            sim, err = test_pair(w1, w2, vocab, embeddings)
            if err:
                print(f"  {w1:15s} - {w2:15s} : SKIP ({err})")
            else:
                sims.append(sim)
                print(f"  {w1:15s} - {w2:15s} : {sim:.4f}")
        if sims:
            print(f"  {'AVERAGE':15s}   {'':15s}   {np.mean(sims):.4f}")
        print()
