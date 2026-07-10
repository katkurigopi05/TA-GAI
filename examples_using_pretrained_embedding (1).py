import os
os.chdir(r"C:\all\Course Slides\Text Analytics and Generative AI\2026spring\06 word_embedding\play with pretrained embedding")

import numpy as np
import read_glove
from tqdm import tqdm
_, word_to_vec_dictionary = read_glove.read_glove_vecs("glove.6B.50d.txt")
# word_to_vec_dictionary.keys()

### example1: word analogy
def cosine_similarity(v1,v2):
    '''
    cos similarity = 1, very similiar vectors
    cos similarity = -1, opposite direction vectors
    cos similarity = 0, not related
    '''
    numerator = np.dot(v1,v2)
    denominator = np.linalg.norm(v1)*np.linalg.norm(v2)
    return numerator/denominator

father = word_to_vec_dictionary["father"]
mother = word_to_vec_dictionary["mother"]
rocket = word_to_vec_dictionary["rocket"]
apple = word_to_vec_dictionary["apple"]
boy = word_to_vec_dictionary["boy"]
girl = word_to_vec_dictionary["girl"]

print(cosine_similarity(father, mother))
print(cosine_similarity(father, apple))
print(cosine_similarity(father-mother, boy-girl))

def analogy(a,b,c,w2v):
    '''
    if a=man, b=woman,c=king,
    output should be queen
    '''
    vec_a = word_to_vec_dictionary[a]
    vec_b = word_to_vec_dictionary[b]
    vec_c = word_to_vec_dictionary[c]
    
    similarity = []
    
    for w in tqdm(w2v.keys()):
        if w not in [a,b,c]:
            similarity.append(cosine_similarity(vec_a-vec_b,
                                      vec_c-w2v[w]))
        else:
            similarity.append(-1)
    
    return list(w2v.keys())[np.argmax(similarity)]

data=[("india","delhi","china"),("boy","girl","duke")]
for i in data:
    print("{}->{}:{}->{}".format(*i,analogy(*i,word_to_vec_dictionary)))

        
### example2: Simple Semantic Search
# providing a keyword, then find out the more relevant documents

def sentence_to_vec(sentence, w2v):
    # compute the average embedding of each word
    words = sentence.lower().split()
    vectors = []
    for w in words:
        if w in w2v:
            vectors.append(w2v[w])
    return np.mean(vectors, axis=0)

def semantic_search(query, documents, w2v, top_k=1):
    query_vec = sentence_to_vec(query, w2v)
    
    scores = []
    for doc in documents:
        doc_vec = sentence_to_vec(doc, w2v)
        score = cosine_similarity(query_vec, doc_vec)
        scores.append(score)
        
    ranked_indices = np.argsort(scores)[::-1]  # use descending order
    print(f"Query: {query}")
    for i in ranked_indices[:top_k]:
        print(f"Score: {scores[i]}")
        print(documents[i])
        
documents = [
    "The final exam will be held next Monday.",
    "Tuition fees must be paid before registration.",
    "The rocket was launched into space.",
    "Students can apply for a tuition waiver."
]

semantic_search("exam schedule", documents, word_to_vec_dictionary)
semantic_search("financial aid", documents, word_to_vec_dictionary)

### example3: Semantic based word correction
def edit_distance(w1, w2):
    # compute the number of characters that we need to fix
    # in this example, we only consider at most 1 character revision
    if abs(len(w1) - len(w2)) > 1:
        return 2
    dp = [[0]*(len(w2)+1) for _ in range(len(w1)+1)]
    for i in range(len(w1)+1):
        dp[i][0] = i
    for j in range(len(w2)+1):
        dp[0][j] = j
    for i in range(1, len(w1)+1):
        for j in range(1, len(w2)+1):
            cost = 0 if w1[i-1] == w2[j-1] else 1
            dp[i][j] = min(
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
                dp[i-1][j-1] + cost
            )
    return dp[-1][-1]

def sentence_to_vec(sentence):
    words = sentence.lower().split()
    vecs = [word_to_vec_dictionary[w] for w in words if w in word_to_vec_dictionary]
    return np.mean(vecs, axis=0)

def correct_word(word, sentence):
    # if a word is not in the dictionary, then it could be a wrong word
    # we just find a word in the dictionary that matches the sentence meaning the best
    if word in word_to_vec_dictionary:
        return word
    sentence_vec = sentence_to_vec(sentence)
    best_word = word
    best_score = -1
    for vocab_word in word_to_vec_dictionary.keys():
        if edit_distance(word, vocab_word) <= 1:
            
            score = cosine_similarity(
                word_to_vec_dictionary[vocab_word],
                sentence_vec
            )
            
            if score > best_score:
                best_score = score
                best_word = vocab_word
    return best_word

sentence = "The roket was launched into space"
words = sentence.lower().split()
corrected = [correct_word(w, sentence) for w in words]
print("Original:", sentence)
print("Corrected:", " ".join(corrected))
