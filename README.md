# Determinants of Happiness and Emotional Well-being: A Bibliometric and NLP Analysis of the Scientific Literature

Group project for the course *Introdução à Ciência de Dados* (Introduction to Data Science), MSc in Data Science for Social Sciences, University of Aveiro, 2024/2025.

## About the project

Happiness and emotional well-being are studied across psychology, economics, health and education. This project maps that literature: how it has grown, who publishes it, and which themes and factors the articles discuss most.

The analysis is based on **2,165 open-access publications** (2,050 of them journal articles) retrieved from **Scopus** with the query:

```
("happiness" OR "emotional well-being" OR "life satisfaction")
AND ("determinants" OR "predictors" OR "factors")
```

limited to publications from 2009 to 2024, in English, in the Social Sciences, in their final publication stage.

The work had three stages:

1. **Bibliometric analysis** (Python and VOSviewer): publications per year, keyword co-occurrence map, most frequent author keywords, most cited documents, and most productive authors and institutions.
2. **Text analysis of the abstracts (NLP):**
   - pre-processing: removal of duplicates, URLs, HTML tags, punctuation, numbers, stopwords and rare or short words; lower-casing, tokenisation and lemmatisation (NLTK);
   - exploration: Bag of Words, bigrams, TF-IDF and part-of-speech tagging, with word clouds;
   - topic modelling with **Latent Dirichlet Allocation** (gensim), with the number of topics chosen by the coherence score (c_v);
   - **K-means clustering** of the documents by their topic distributions (k chosen with the elbow method), visualised with PCA;
   - topic trends over time and a sentiment analysis of the abstracts (TextBlob).
3. **Interactive dashboard** built with **Streamlit**, presenting the main results.

## Main findings

- The number of publications grows from 12 in 2009 to 340 in 2023, more steeply from 2018 and again from 2020, when the COVID-19 pandemic brought more attention to mental health. "covid19 pandemic" is the most frequent bigram in the abstracts.
- The most frequent terms in the abstracts include *relationship*, *school*, *family*, *work*, *age* and *stress*.
- LDA identified five topics:

  | Topic | Main terms | Theme |
  |---|---|---|
  | 1 | age, marital, stress, relationship, discrimination, abuse, work | Personal relationships, stress and adverse experiences |
  | 2 | anxiety, depression, stress, youth, caregivers, community | Mental health of young people and community support |
  | 3 | work, children, pregnancy, conflict, family, career | Work–family balance |
  | 4 | learning, school, environment, personality, strengths, emotions | School environment and personal development |
  | 5 | adolescents, school, income, religiosity, university, motivation | Adolescents, education and socio-economic factors |

- Overall, the literature associates happiness with several groups of factors at once (relationships, mental health, work and education, socio-economic conditions), which supports a multidimensional reading of well-being.

These results describe what the literature studies, not causal effects: a factor that appears often in the abstracts is a frequent research topic, not necessarily the strongest determinant of happiness. The sentiment analysis uses a general-purpose lexicon (TextBlob), so it describes the tone of the abstracts and should be read with caution.

## Repository contents

| File | Content |
|---|---|
| `ProjetoICD_AnaliseBibliometrica.ipynb` | Bibliometric analysis |
| `ProjetoICD_NLP.ipynb` | Pre-processing, text analysis, LDA, clustering, trends and sentiment |
| `ProjetoICD_AnaliseBibliometrica.html`, `ProjetoICD_NLP.html` | The two notebooks exported with their outputs, readable without running the code |
| `dashboard.py` | Streamlit dashboard |

## How to run

Install the dependencies (Python 3.10 or later recommended):

```
pip install pandas numpy matplotlib seaborn plotly scikit-learn nltk gensim pyLDAvis wordcloud textblob streamlit altair geopy jupyter
```

The data are not included in this repository (see *Data* below). To reproduce the analysis:

1. Run the Scopus query above with the same filters and export the results as CSV, saved as `scopus.csv` in the project folder.
2. Run the notebooks with Jupyter, first the bibliometric analysis and then the NLP notebook. The NLP notebook creates the processed file used by the dashboard; save it as `scopus_normalizado.csv`.
3. To open the dashboard, from the folder that contains `dashboard.py` and the two CSV files:

```
streamlit run dashboard.py
```

The keyword co-occurrence map is embedded from VOSviewer Online and needs an internet connection.

## Tools

Python (pandas, NLTK, gensim, pyLDAvis, scikit-learn, TextBlob, matplotlib, seaborn, plotly, wordcloud), VOSviewer, Streamlit, Jupyter.

## Authors

Catarina Fernandes, Fátima Rbaibi and Isabela Alves.

## Data

The article metadata come from Scopus (Elsevier) and are subject to its terms of use, so the raw export (`scopus.csv`, 2,165 records) and the processed file (`scopus_normalizado.csv`, 2,163 records after removing duplicates) are not published here. The query and filters above allow the dataset to be retrieved again; a new export may differ slightly, because Scopus is updated continuously. The HTML files show all the outputs of the original run.
