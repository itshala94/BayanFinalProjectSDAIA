# BayanFinalProjectSDAIA
Bayan is a bilingual NLP system that analyzes Arabic and English citizen feedback using Transformer models. It integrates privacy protection, topic and sentiment classification, named entity recognition, semantic search, re-ranking, and extractive question answering.
# Bayan | بيان — Bilingual Citizen Feedback Analysis

**Final Project — Natural Language Processing with Transformers | SDAIA Academy**

## Project Overview

Bayan is a bilingual natural language processing (NLP) system for analyzing Arabic and English citizen feedback. It combines text preprocessing and personal information masking, topic classification, sentiment classification, named entity recognition (NER), semantic search with re-ranking, and extractive question answering (QA). The project is implemented as a Google Colab notebook and presents structured JSON results for example feedback messages.

## Problem Description

Citizen feedback can be multilingual, informal, ambiguous, and written in different Arabic dialects. Manually routing feedback, identifying sentiment, and finding similar cases can be time-consuming. Bayan explores how multilingual transformer models can support these tasks while reducing exposure of personal information. It is an academic prototype, not a deployed citizen-facing service.

## Dataset and Models Used

The project uses the course-provided Bayan feedback dataset (`bayan_feedback.csv`). The original file contained 12,000 records; 11,496 remained after preprocessing and duplicate/missing-data handling. The data includes feedback text, topic and sentiment labels, and language/dialect information. Topics include appointments, billing, permits, waste, outage, account access, digital services, and transport.

The dataset was stratified by topic using a fixed random seed (42). The held-out test set was used for final evaluation.

| Split | Records | Approximate proportion |
|---|---:|---:|
| Training | 8,046 | 70% |
| Validation | 1,725 | 15% |
| Test | 1,725 | 15% |
| Total | 11,496 | 100% |

| Component | Approach / checkpoint |
|---|---|
| Preprocessing | Unicode normalization, whitespace cleanup, and pattern-based masking of phone numbers, IDs, and email addresses |
| Baseline classifiers | TF-IDF features + Linear SVM (LinearSVC) |
| Topic classifier | `bert-base-multilingual-cased`, fine-tuned for topic labels |
| Sentiment classifier | `bert-base-multilingual-cased`, fine-tuned for sentiment labels |
| Dialect-aware classifier | Multilingual BERT with additional Gulf examples from the training split |
| Named entity recognition | `Davlan/xlm-roberta-base-ner-hrl` |
| Semantic embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Similarity search | FAISS `IndexFlatIP` with normalized embeddings |
| Re-ranking | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Extractive question answering | `deepset/xlm-roberta-base-squad2` |

The fine-tuning configuration used two epochs, a training batch size of eight, a learning rate of `2e-5`, and a maximum sequence length of 128. A separate dialect-aware topic classifier was trained by increasing the representation of Gulf examples only in the training data. The original classifier was retained for comparison.

For NER and QA, the compatible XLM-RoBERTa base tokenizer (`FacebookAI/xlm-roberta-base`) is explicitly loaded to address tokenizer-loading compatibility in the Colab environment. The task-specific model checkpoints remain unchanged.

## Workflow / Architecture

```text
Arabic or English feedback
          |
          v
Text normalization and PII masking
          |
          +--> Topic classifier (BERT)
          +--> Sentiment classifier (BERT)
          +--> Pretrained named entity recognition
          +--> Semantic search (multilingual embeddings + FAISS)
                          |
                          v
                    Cross-Encoder re-ranking
          |
          v
Structured JSON result
(masked_text, topic, sentiment, entities, similar_cases)

Separate QA demonstration:
Question + approved context --> Extractive QA --> Answer or None
```

The FAISS index contains 8,046 training documents. Semantic search retrieves up to 30 candidates, and the Cross-Encoder re-ranks them to return the top 10. Search outputs shown for evaluation use case IDs, scores, topic labels, and dialect labels rather than citizen-message text.

## Results and Evaluation

### Final classification results

The following metrics were obtained on the held-out test set (1,725 records), not the validation set.

| Task | Model | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Topic | TF-IDF + SVM | 80.5% | 80.4% |
| Topic | Multilingual BERT | **88.9%** | **89.4%** |
| Sentiment | TF-IDF + SVM | 88.3% | 88.1% |
| Sentiment | Multilingual BERT | **90.6%** | **90.4%** |

BERT outperformed the baseline on both tasks. Topic Macro-F1 improved by 9.0 percentage points, while sentiment Macro-F1 improved by 2.3 percentage points. The improvement was larger for topic classification. The notebook includes a comparison plot and a discussion of observed errors.

### Gulf dialect evaluation

| Model | Gulf Macro-F1 | Test examples |
|---|---:|---:|
| Original BERT | **86.5%** | 406 |
| Dialect-aware BERT | 86.3% | 406 |

Increasing the representation of Gulf examples did not improve the Gulf test result in this experiment. Macro-F1 decreased by 0.2 percentage points, suggesting that oversampling alone was insufficient.

### Semantic search and re-ranking

For the selected Arabic appointment-related query, the retrieved results were compared as follows:

| Observed property among top 10 results | Before re-ranking | After re-ranking |
|---|---:|---:|
| Cases labeled as appointments | 6 | 5 |
| Arabic cases (Gulf, Egyptian, or MSA) | 0 | 4 |

After re-ranking, the highest-ranked case was a Gulf Arabic appointment case. Language alignment improved, but the number of appointment-labeled results decreased. This illustrates a trade-off for the selected query rather than a general retrieval-quality improvement. Embedding similarity scores and Cross-Encoder scores use different scales and are not directly comparable. A larger relevance-labeled evaluation is needed.

### Named entity recognition, service integration, and QA

- The pretrained NER demonstration identified person and location entities in an illustrative Arabic message. This is a qualitative example, not an entity-level F1 measurement.
- The integrated service produced structured JSON for an Arabic appointment complaint and an English billing message. The Arabic message was classified as `appointments` with `neutral` sentiment; the English message was classified as `billing` with `positive` sentiment. The Arabic sentiment prediction illustrates a possible limitation on complaint interpretation.
- In the QA demonstration, the model correctly extracted `Arabic and English` from the project-description context and returned `None` for a question about an unavailable customer-support phone number. Both demonstration tests succeeded; they do not establish overall QA accuracy.

### Classification error analysis

Five selected topic-classification errors were privately reviewed. Four were incorrectly classified as appointments, and one as billing. These examples expressed general complaints, repeated requests or delayed responses without identifying the underlying service explicitly. The lack of topic-specific information may have contributed to ambiguous classification. The notebook reports case IDs and label comparisons without publishing citizen-message text.

## Technologies Used

- Python and Google Colab
- pandas and NumPy
- scikit-learn
- PyTorch
- Hugging Face Transformers, Datasets, and Accelerate
- Sentence Transformers and Cross-Encoder
- FAISS (CPU package)
- Matplotlib
- Google Drive for trained-model storage

## How to Run the Notebook

1. Open the submitted `.ipynb` notebook in Google Colab.
2. For training, select a GPU runtime if available. CPU is supported for the data preparation and retrieval demonstration, but training and embedding generation may be slower.
3. Run the setup cells to install the required packages. The project uses `transformers==4.57.3`.
4. Use the original course-provided `bayan_feedback.csv`, available only to authorized participants. Upload it to `/content/bayan_feedback.csv` or configure the dataset directory in TODO 2 according to your authorized Drive location.
5. Connect Google Drive when prompted. Trained classifiers are saved under `MyDrive/bayan_project` in the notebook's configured output directory.
6. Run the notebook cells in order for a fresh reproduction: load data, preprocess it, split it, train the baseline and transformer classifiers, perform the dialect experiment, run NER and retrieval, integrate the service, demonstrate QA, and evaluate the final models.
7. Review the results and the Arabic/English demonstration in the notebook. The final evaluation should use the held-out test set without changing training settings based on its results.

Existing training checkpoints are intended for resuming the same experiment. Use a fresh output directory when intentionally starting a different experiment. Re-running training requires access to the authorized dataset and sufficient computing resources. The submitted notebook includes the recorded results, so training is not needed simply to inspect them.

This simplified course project runs as a notebook and does not require a deployed service or a `make serve` command.

## Limitations and Future Improvements

- Pattern-based PII masking does not guarantee detection of every form of sensitive information. Improve coverage using additional private tests and review output before sharing.
- Generic feedback can be difficult to classify without information about the underlying service. Review ambiguous labels and incorporate additional service context when authorized.
- Improve Gulf dialect performance through more diverse dialect-specific data and validation-based sampling experiments.
- Evaluate NER on labeled Arabic and English examples, including dialect-specific and boundary cases.
- Use a broader relevance-labeled query set to assess whether re-ranking improves retrieval consistently across languages and topics.
- Evaluate QA on more answerable and unanswerable questions from approved service documents, including Arabic examples.
- Improve environment reproducibility, runtime efficiency, and monitoring before considering production deployment.

## Data Privacy and Responsible Use

The course dataset is not redistributed in this repository. Raw citizen messages, restricted data, sensitive personal information, and trained-model checkpoints should not be published without authorization. The notebook uses masking and non-sensitive demonstration inputs; evaluation reports aggregate metrics and non-textual case identifiers. Bayan is a course prototype and its predictions should be reviewed before any real-world use.

## SDAIA Academy GitHub Repository Link

[https://github.com/SDAIAAcademy](https://github.com/SDAIAAcademy)
