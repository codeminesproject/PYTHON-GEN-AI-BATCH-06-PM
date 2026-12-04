
from sklearn.feature_extraction.text import CountVectorizer

sentences = ["food is good",
             "food is bad",
             "food is not bad"]

cv = CountVectorizer()

X = cv.fit_transform(sentences)

print("Vocabulary:")
print(cv.vocabulary_)

print("Bag of Words Matrix:")
print(X.toarray())

