import numpy as np
import os
import re
import json


def read_data(folder):
    text = ""   # i made this empty string so i can store entire movie scripts in here

    # i go through all the folders and find all .txt files and add them to text string
    for file in sorted(os.listdir(folder)):
        if file.endswith(".txt"):
            with open(os.path.join(folder, file), "r", encoding="utf8") as f:
                text += f.read() + "\n"

    # Some of this is basic preprocessing, but other stuff is for movie script specifically because i wanted to use them.
    text = text.lower()  # make everything lowercase so words like "Sarah" and "sarah" are treated the same

    # remove scene headings like "INT." or "EXT." that appear in scripts
    text = re.sub(r'\b(ext|int)\.\s*', ' ', text)

    # remove editing directions like "CUT TO:", "FADE IN:", "DISSOLVE TO", etc
    text = re.sub(r'\b(cut to|fade in|fade out|dissolve to|smash cut)\b:?', ' ', text)

    # remove things like "SUPER:" or "IMAGE:" which are production notes in scripts
    text = re.sub(r'\b(super|image|title card)\s*:', ' ', text)

    # remove "(CONT'D)" which appears when a character continues speaking
    text = re.sub(r'\(cont\'?d\)', ' ', text)

    # remove voice annotations like "(V.O.)", "(O.S.)", "(O.C.)"
    text = re.sub(r'\b(v\.o\.|o\.s\.|o\.c\.)\b', ' ', text)

    # remove long dashed separators like "------" that sometimes split scenes
    text = re.sub(r'-{3,}', ' ', text)

    # remove everything except letters, numbers, spaces and apostrophes
    # this strips punctuation like ! , . ? etc
    text = re.sub(r"[^a-z0-9\s']", " ", text)

    # collapse repeated apostrophes like "''" into a single one
    text = re.sub(r"'+", "'", text)

    # remove apostrophes that are not inside words (keeps contractions like "don't" but removes stray ones)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)

    # replace multiple spaces with a single space
    text = re.sub(r"\s+", " ", text)

    # this is where i finally get the tokens
    words = text.split()

    return words


def build_vocab(words, min_count=3):

    # here i remove extremely frequent words that do not carry much meaning
    stopwords = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'is', 'it', 'this', 'that', 'are', 'was', 'were',
        'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'shall', 'can', 'need', 'dare',
        'not', 'so', 'no', 'nor', 'as', 'if', 'then', 'than', 'too', 'very',
        'just', 'about', 'above', 'after', 'again', 'all', 'am', 'any',
        'because', 'been', 'before', 'being', 'below', 'between', 'both',
        'during', 'each', 'few', 'from', 'further', 'here', 'how',
        'into', 'its', 'itself', 'more', 'most', 'must', 'myself',
        'once', 'only', 'other', 'our', 'ours', 'ourselves', 'out',
        'over', 'own', 'same', 'she', 'he', 'her', 'him', 'his',
        'some', 'such', 'there', 'these', 'they', 'them', 'their',
        'through', 'under', 'until', 'up', 'we', 'what', 'when',
        'where', 'which', 'while', 'who', 'whom', 'why', 'you', 'your'
    }

    counts = {}
    # dictionary that will store how many times each word appears
    # for example: {"the": 1500, "terminator": 200, "sarah": 180}

    # here i count frequency of every word in the dataset
    for w in words:
        counts[w] = counts.get(w, 0) + 1
        # counts.get(w, 0) means:
        # if the word already exists in dictionary then return its count
        # if it doesn't exist then return 0
        # then i add +1 to update the frequency

    vocab = {}
    # this is the dictionary i will use that will map word to integer id
    # for example: {"the":0, "terminator":1, "sarah":2}

    idx_to_word = {}
    # reverse mapping id to word, basically the other way around
    # for example: {0:"the", 1:"terminator", 2:"sarah"}

    freqs = []
    # list that will store frequencies of the words that remain in the vocabulary
    # i will need this later for negative sampling and subsampling

    idx = 0
    # starting at 0

    # now i go through every word and its count
    for w, c in counts.items():

        # filter out rare words AND stopwords
        if c >= min_count and w not in stopwords:

            vocab[w] = idx
            # give this word the next available id

            idx_to_word[idx] = w
            # also save the reverse so i can recover the word later

            freqs.append(c)
            # save the frequency of this word

            idx += 1
            # move to the next id for the next word

    freqs = np.array(freqs)
    # convert the frequency list into a numpy array
    # numpy arrays are faster for mathematical operations later

    return vocab, idx_to_word, freqs


def tokens_to_ids(words, vocab):
    # because skip-gram algorithm works on integer IDs, not strings
    # i basically have the whole script but in form of id's
    token_ids = []
    for w in words:
        if w in vocab:
            token_ids.append(vocab[w])
    
    # then i convert to numpy array for faster processing in training
    return np.array(token_ids, dtype=np.int32)


def generate_training_pairs(token_ids, window=5):

    # Here i create skip-gram training pairs from a sequence of token IDs
    # The idea is that each word in the sequence gets a turn as the "center word"
    # I look at words surrounding it (within a random window) as "context words"
    # For each center word and each context word, i create a training pair: (center_word_id, context_word_id)

    pairs = []
    sequence_length = len(token_ids)
    
    # Each word gets a turn as the center word
    for i in range(sequence_length):
        center_word_id = token_ids[i]
        
        # Random window size (1 to window) gives variety in training
        context_size = np.random.randint(1, window + 1)
        
        # Define window boundaries around the center word
        # Don't go before the start of sequence or after the end
        window_start = max(0, i - context_size)
        window_end = min(sequence_length, i + context_size + 1)
        
        # Look at all words in the window as potential context words
        for j in range(window_start, window_end):
            
            # Skip the center word itself because no self-pairs allowed
            if j != i:
                context_word_id = token_ids[j]
                pairs.append((center_word_id, context_word_id))
    
    return np.array(pairs, dtype=np.int32)

def create_negative_sampling_distribution(frequencies):
   
    # Common words would be chosen too often.
    # So i apply a 0.75 power to each frequency (this specific number is proven by experimenting to work the best)
    # This reduces the probability of extremely common words and increases the relative probability of less common ones
    adjusted_frequencies = []
    for freq in frequencies:
        adjusted = freq ** 0.75
        adjusted_frequencies.append(adjusted)
    
    # This is just the sum total
    total_adjusted = 0.0
    for value in adjusted_frequencies:
        total_adjusted += value
    
    # Now each value is divided by total
    # This makes them sum to 1.0, like a proper probability distribution
    probabilities = []
    for value in adjusted_frequencies:
        prob = value / total_adjusted
        probabilities.append(prob)
    
    # Return as numpy array for efficient random sampling during training
    return np.array(probabilities)

def pick_negative_words(probability_distribution, how_many_to_pick):

    # The idea is to randomly select words to use as negative examples during training
    # Common words appear more often, so they get picked more often
    # But any word can be picked because being "negative" has no inherent meaning
    
    vocab_size = len(probability_distribution)
    
    # Here i use numpy to do the random picking for us
    negative_samples = np.random.choice(
        vocab_size,                 # Pick from word IDs 0, 1, 2... up to vocab_size-1
        size=how_many_to_pick,      # How many IDs to pick
        p=probability_distribution  # The probability (chance) for each word to be picked
    )
    
    return negative_samples


def train_word2vec(token_ids, vocab_size, freq_dist, embedding_dim=100, epochs=15, lr=0.025, min_lr=0.0001, neg_samples=5, window=5, patience=3):

    # Matrix 1
    # For when words are the main focus
    # Start with tiny random numbers so they're not all identical
    center_embeddings = np.random.uniform(-0.5/embedding_dim, 0.5/embedding_dim, (vocab_size, embedding_dim))

    # Matrix 2
    # For when words are the neighbours around a center word
    # Start with zeros we'll learn these during training
    context_embeddings = np.zeros((vocab_size, embedding_dim))
    
    # make all training pairs once
    pairs = generate_training_pairs(token_ids, window)
    np.random.shuffle(pairs)
    
    # i will process in batches of this size, pretty standard
    batch_size = 256
    
    best_loss = float('inf')
    epochs_without_improvement = 0

    for epoch in range(epochs):
        total_loss = 0

        # shuffle at start of each epoch so model sees different order
        np.random.shuffle(pairs)

        # learning rate decays linearly each epoch but never goes below min_lr
        current_lr = max(min_lr, lr * (1 - epoch/epochs))
        
        # loop through batches
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i+batch_size]
            centers = batch[:, 0]
            contexts = batch[:, 1]
            
            # get vectors for this batch
            center_vecs = center_embeddings[centers]
            context_vecs = context_embeddings[contexts]
            
            # positive scores (dot product)
            pos_scores = np.sum(center_vecs * context_vecs, axis=1)
            # clip to avoid overflow in exp
            pos_scores = np.clip(pos_scores, -10, 10)
            # this is standard sigmoid, basically turns any number into  a probability between 0 and 1
            pos_probs = 1/(1 + np.exp(-pos_scores))
            # if model is right (prob close to 1): -log(~1) = 0 (small loss, barely update)
            # if model is wrong (prob close to 0): -log(~0) = infinity (huge loss, big update)
            # the 1e-10 just prevents log(0) which would break everything
            pos_loss = -np.log(pos_probs + 1e-10)
            
            # pick negative samples for each center word in the batch
            # i call my function for each row because it expects a single number of samples
            neg_idxs = []
            for _ in range(len(batch)):
                neg = pick_negative_words(freq_dist, neg_samples)
                neg_idxs.append(neg)
            neg_idxs = np.array(neg_idxs)
            
            neg_vecs = context_embeddings[neg_idxs]
            
            # negative scores
            neg_scores = np.sum(center_vecs[:, np.newaxis, :] * neg_vecs, axis=2)
            neg_scores = np.clip(neg_scores, -10, 10)
            neg_probs = 1/(1 + np.exp(neg_scores))
            neg_loss = -np.sum(np.log(neg_probs + 1e-10), axis=1)
            
            # total loss for this batch
            batch_loss = np.sum(pos_loss + neg_loss)
            total_loss += batch_loss
            
            # POSITIVE GRADIENTS (pulls vectors closer)
            # formula: (sigmoid(score) - 1) * the_other_vector
            pos_grad = (pos_probs - 1).reshape(-1, 1)
            grad_center_pos = pos_grad * context_vecs
            grad_context_pos = pos_grad * center_vecs

            # NEGATIVE GRADIENTS (pushes vectors apart)
            # formula: (1 - sigmoid(-score)) * the_other_vector
            neg_grad = (1 - neg_probs).reshape(len(batch), neg_samples, 1)
            grad_center_neg = np.sum(neg_grad * neg_vecs, axis=1)

            # UPDATE ALL VECTORS
            grad_center = grad_center_pos + grad_center_neg
            center_embeddings[centers] -= current_lr * grad_center
            context_embeddings[contexts] -= current_lr * grad_context_pos

            for k in range(neg_samples):
                neg_context_grad = neg_grad[:, k, :] * center_vecs
                np.add.at(context_embeddings, neg_idxs[:, k], -current_lr * neg_context_grad)
        
        avg_loss = total_loss / len(pairs)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")

        # early stopping - if loss hasn't improved for 'patience' epochs, stop. This part is simple
        if avg_loss < best_loss:
            best_loss = avg_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break
    
    # average both embeddings because they capture different perspectives
    # center embeddings learned to predict context, context embeddings learned to be predicted
    # averaging them should give better results
    final_embeddings = (center_embeddings + context_embeddings) / 2
    
    return final_embeddings

if __name__ == "__main__":
    print("Wait a sec lol, this might take time")
    words = read_data("data")
    vocab, idx_to_word, freqs = build_vocab(words)
    token_ids = tokens_to_ids(words, vocab)
    neg_dist = create_negative_sampling_distribution(freqs)

    print("Okay now it will start training it")
    embeddings = train_word2vec(
        token_ids, len(vocab), neg_dist, embedding_dim=100, epochs=15
    )
    
    # save the averaged embeddings
    model_data = {
        "vocab": vocab,
        "idx_to_word": {str(k): v for k, v in idx_to_word.items()},
        "embeddings": embeddings.tolist()
    }
    
    with open("word2vec_model.json", "w") as f:
        json.dump(model_data, f)
    
    print("Model saved to word2vec_model.json")