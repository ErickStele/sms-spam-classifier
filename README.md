# SMS spam detection

An exploratory analysis of the SMS Spam Collection and a text classifier that separates spam from normal
messages. The final model (a linear SVM on character n-grams) finds 94.7% of the spam messages in the test set
and flags only 3 of 904 normal messages as spam.

This was my first portfolio project in Codecademy's AI Engineering path. It started as a plain exploratory
analysis with pandas and matplotlib, and I later came back to it to add the classifier.

## Data

The [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) contains 5,574 English
SMS messages from around 2010, each labelled as `ham` (normal) or `spam`. 747 of them (13.4%) are spam.
There are no missing values, but 403 messages are exact duplicates, mostly repeated spam campaigns and short
replies like "Ok". I removed them before training, so the same message cannot appear in both the training and
the test set.

The raw file is in `data/sms_spam_collection.tsv`. It is tab-separated without a header, and some messages
contain quote characters, so it has to be read with `quoting=csv.QUOTE_NONE`.

## What the data shows

Spam messages are about twice as long as normal ones (median 149 vs. 52 characters), and many of them sit
just below the 160-character limit of a single SMS.

<img src="images/message_length.png" width="65%" />

A few simple patterns already separate the two classes surprisingly well:

| Message contains | Ham | Spam |
|---|---|---|
| a number with 5+ digits (phone number, short code) | 0.1% | 78.3% |
| a currency sign | 0.4% | 34.4% |
| the word "free" | 1.2% | 22.8% |
| a web address | 0.3% | 16.2% |

## Classifier

I split the deduplicated data into 80% training and 20% test data (stratified), turned the messages into
TF-IDF features and compared three models: Multinomial Naive Bayes, logistic regression and a linear SVM.
For the features I tried both words (single words and word pairs) and character n-grams, which cope better
with SMS spelling like "txt" or "2nite". Everything was tuned in one `GridSearchCV` with 5-fold
cross-validation, using the F1 score for spam as the metric, since accuracy is misleading when only 13% of the
messages are spam.

Best cross-validated F1 score for spam:

| Model | Words | Character n-grams |
|---|---|---|
| Linear SVM | 0.945 | **0.965** |
| Logistic regression | 0.938 | 0.963 |
| Multinomial Naive Bayes | 0.940 | 0.956 |

Character n-grams won for every model, and the models themselves were close. The features mattered more than
the choice of algorithm.

**Test set (1,035 messages, 131 of them spam):**

| | Precision | Recall | F1 |
|---|---|---|---|
| Spam | 0.976 | 0.947 | 0.961 |
| Ham | 0.992 | 0.997 | 0.994 |

<p>
  <img src="images/confusion_matrix.png" width="38%" />
  <img src="images/spam_words.png" width="58%" />
</p>

The mistakes are easy to understand. Two of the three false positives contain spam-like wording ("FREE SMS",
"daily text"), and the missed spam messages read like normal advertising or event announcements. To see which
words drive the decision, I also trained a word-based logistic regression: calls to action ("txt", "call",
"reply", "claim") and prices like "150p" point to spam, personal words like "me", "my" and "ok" to ham.

## Limitations

The messages are more than 15 years old and mostly from the UK and Singapore. Spam today looks different
(phishing links, fake parcel notifications), so the model would need newer data before it could be used for
real. With only 131 spam messages in the test set, the scores can also move noticeably with a different split.

## Running the notebook

```bash
git clone https://github.com/ErickStele/sms-spam-classifier.git
cd sms-spam-classifier
python -m pip install -r requirements.txt
python -m notebook
```

Then open `notebooks/sms_spam_detection.ipynb` and run all cells. The dataset is included, so no download is
needed.

```
sms-spam-classifier/
├── data/
│   └── sms_spam_collection.tsv
├── images/                     # figures used in this README
├── notebooks/
│   └── sms_spam_detection.ipynb
├── requirements.txt
└── LICENSE
```

## Source

Tiago A. Almeida, José María Gómez Hidalgo and Akebo Yamakami (2011). Contributions to the Study of SMS Spam
Filtering: New Collection and Results. *Proceedings of the 2011 ACM Symposium on Document Engineering*.
Dataset via the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
