import { readdir, readFile, stat } from "fs/promises";

// A document is a chunk of text plus the category it belongs to.
// This interface is the shape every document in the program follows.
interface LabeledDoc {
  category: string;
  text: string;
}

// tokenize: takes raw text and hands back a clean list of words.
// Lowercases everything, deletes punctuation, splits on spaces,
// and drops the empty pieces that double spaces leave behind.
// The words stay words here, the numbers get attached later in train.
function tokenize(text: string): string[] {
  const cleaned = text.toLowerCase().replace(/[^a-z0-9 ]/g, "");
  const words = cleaned.split(" ").filter(word => word.length > 0);
  return words;
}

// loadDocuments: walks a folder and every folder inside it,
// reads each .txt file it finds, tags the text with the category,
// and returns all of them as one list of labeled documents.
async function loadDocuments(folder: string, category: string): Promise<LabeledDoc[]> {
  const documents: LabeledDoc[] = [];
  const names = await readdir(folder);

  // Go through the names one at a time.
  for (const name of names) {
    const path = folder + "/" + name;
    const info = await stat(path);

    if (info.isDirectory()) {
      // A folder: run this same function on it and add
      // everything it finds into this pile.
      const found = await loadDocuments(path, category);
      documents.push(...found);
    } else if (name.endsWith(".txt")) {
      // A text file: read the words out of it, tag them
      // with the category, and land them in the pile.
      const text = await readFile(path, "utf-8");
      documents.push({ category: category, text: text });
    }
    // Anything that is not a folder or a .txt file is ignored.
  }

  return documents;
}

// splitTrainTest: shuffles the pile and cuts it into two lists.
// About 80% becomes training data, the model learns from those.
// The other 20% is held back as the test, the honest quiz the
// model never got to study for.
function splitTrainTest(documents: LabeledDoc[]): { train: LabeledDoc[]; test: LabeledDoc[] } {
  const shuffled = [...documents];

  // Shuffle: walk the list backwards and swap each item
  // with a random one earlier in the list.
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    const temp = shuffled[i];
    shuffled[i] = shuffled[j];
    shuffled[j] = temp;
  }

  const cut = Math.floor(shuffled.length * 0.8);
  return {
    train: shuffled.slice(0, cut),
    test: shuffled.slice(cut),
  };
}

// The Naive Bayes classifier. Train counts words per category.
// Predict scores new text against every category and the
// highest score wins.
class NaiveBayes {
  // How many training documents each category had (for the prior).
  docCounts = new Map<string, number>();
  // For each category, how many times each word showed up in it.
  wordCounts = new Map<string, Map<string, number>>();
  // Total number of words seen in each category.
  totalWords = new Map<string, number>();
  // Every word seen anywhere in training, the vocabulary.
  vocab = new Set<string>();
  // Total training documents across all categories.
  totalDocs = 0;

  train(documents: LabeledDoc[]): void {
    for (const doc of documents) {
      this.totalDocs++;
      this.docCounts.set(doc.category, (this.docCounts.get(doc.category) ?? 0) + 1);

      // Make sure this category has a word count table.
      if (!this.wordCounts.has(doc.category)) {
        this.wordCounts.set(doc.category, new Map<string, number>());
      }
      const counts = this.wordCounts.get(doc.category)!;

      // Count every word in this document under its category.
      for (const word of tokenize(doc.text)) {
        this.vocab.add(word);
        counts.set(word, (counts.get(word) ?? 0) + 1);
        this.totalWords.set(doc.category, (this.totalWords.get(doc.category) ?? 0) + 1);
      }
    }
  }

  predict(text: string): string {
    const words = tokenize(text);
    let bestCategory = "";
    let bestScore = -Infinity;

    // Score the text against every category we trained on.
    for (const category of this.docCounts.keys()) {
      // Start with the log of the prior: how common this
      // category was in training.
      let score = Math.log(this.docCounts.get(category)! / this.totalDocs);
      const counts = this.wordCounts.get(category)!;
      const total = this.totalWords.get(category)!;

      for (const word of words) {
        const count = counts.get(word) ?? 0;
        // Laplace smoothing: the +1 on top and the vocabulary
        // size added on the bottom mean a word the category
        // never saw still gets a tiny probability instead of
        // zero, and zero would wipe out the whole score.
        const probability = (count + 1) / (total + this.vocab.size);
        // Logs turn multiplication into addition, so the
        // score just keeps adding each word's log probability.
        score += Math.log(probability);
      }

      if (score > bestScore) {
        bestScore = score;
        bestCategory = category;
      }
    }

    return bestCategory;
  }
}

// evaluate: runs the classifier on every held-back test document
// and reports how many it got right, as a percent.
function evaluate(classifier: NaiveBayes, testDocuments: LabeledDoc[]): number {
  let correct = 0;

  for (const doc of testDocuments) {
    const guess = classifier.predict(doc.text);
    if (guess === doc.category) {
      correct++;
    }
  }

  const accuracy = correct / testDocuments.length;
  console.log("Correct: " + correct + " out of " + testDocuments.length);
  console.log("Accuracy: " + (accuracy * 100).toFixed(1) + "%");
  return accuracy;
}

// main: wires everything together. Loads the three category
// folders, merges them into one pile, splits it, trains on the
// training part, and evaluates on the held-back part.
async function main(): Promise<void> {
  const categories = ["sports", "politics", "technology"];
  const allDocs: LabeledDoc[] = [];

  for (const category of categories) {
    const docs = await loadDocuments("data/" + category, category);
    allDocs.push(...docs);
  }
  console.log("Loaded " + allDocs.length + " documents.");

  const { train, test } = splitTrainTest(allDocs);

  const classifier = new NaiveBayes();
  classifier.train(train);

  evaluate(classifier, test);
}

main();