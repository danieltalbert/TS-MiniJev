# Overview

I built a Naive Bayes text classifier from scratch in TypeScript to learn how a real machine learning algorithm works underneath, without leaning on a library to do the thinking for me. The program reads short documents from folders, one folder per category, learns the word patterns of each category from labeled examples, and then predicts the category of documents it has never seen.

The software loads text files with a recursive folder walker, splits them into a training set and a held-out test set, trains the classifier by counting words per category, and scores new text using log probabilities with Laplace smoothing so unseen words do not break the math. It finishes by reporting its accuracy on the held-out documents. On the starter dataset of 24 short documents (sports, politics, and technology), it loads all 24 documents and classifies the held-out test documents at about 60% accuracy, with the exact number varying run to run because the train and test split is shuffled.

My purpose for writing this software was to learn TypeScript the way it is actually used in larger projects: strong types, interfaces, classes, generics like Map and Set, and asynchronous file work, all wrapped around an algorithm I had to understand well enough to explain line by line.

[Software Demo Video](https://youtu.be/FahPZ6sVm2Q)

# Development Environment

I developed this in Visual Studio Code on macOS and ran it from the terminal with Node.js, using tsx to execute the TypeScript directly.

The program is written in TypeScript. The only library it uses is Node's built-in fs/promises module for reading folders and files asynchronously. The classifier itself is written from scratch with no machine learning libraries.

# Useful Websites

- [TypeScript Documentation](https://www.typescriptlang.org/docs/)
- [Node.js File System API](https://nodejs.org/api/fs.html)
- [How To Set Up a New TypeScript Project](https://www.digitalocean.com/community/tutorials/typescript-new-project)

# Future Work

- Add the embedding-averaging variant I planned, which represents each document by averaging word vectors instead of counting words, and compare its accuracy against Naive Bayes.
- Add Jest tests for the tokenizer and the classifier so changes can be verified automatically.
- Train it on a much larger document set so the accuracy measurement is more meaningful.
