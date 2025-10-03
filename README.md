Text Classification Project

This project showcases the process of building and compare two seperate machine learning models, namely naive bayes and XGBoost for text classification. It includes preprocessing setps, EDA, comparison between the models, and a ready script for testng purposes.

                               -- Structure --

Datasets/
    Emotion_classify_Data.csv
    Preprocessed_Emotion_classify_Data.csv
Notebooks/
    eda.ipynb
    models.ipynb
    preprocessing.ipynb
src/
    word_classification.py


                                -- Dataset --

Source: https://www.kaggle.com/datasets/abdallahwagih/emotion-dataset
Description: Dataset publicly accessible in Kaggle. It has two columns 'Comment' which contain short sentences and 'Emotion' which has three labels anger, fear, joy for labeling the sentence as to what emotion they portray. Anger and joy label share the exact number of rows labeled after them with 2000 each, meanwhile 1937 rows are labeled as fear.

                                -- Model Comparison --


                                XGBoost                                                     Naive Bayes

Accuracy:                       0.93                                                            0.89

Precision (Per Class): [0.92929293, 0.9742268, 0.91584158]                              [0.88235294 0.88604651 0.92]

Recall (Per Class): [0.93877551, 0.90865385, 0.97368421]                                [0.91836735 0.91586538 0.84736842] 

F1 Score (Per Class): [0.93401015, 0.94029851, 0.94387755]                              [0.9 0.90070922 0.88219178]

Note:  
 XGboost provces to be the superior model for the task at hand arguably due to its decision tree's capabilities to caputre complex and non-linear relationship patterns in the data. Notebaly for XGboost TF-IDF vectorizer was used, meanwhile for Naive Bayes Count Vectroizer was used. 



How to Use

1. Clone this repo

git clone https://github.com/ErisLlks/text-classification-project.git

2. Install the neccesary packages

pip install -r requirements.txt

3. Run the script

python src/word_classification.py

Enter a sentence: I am feeling frustrated



--------------------------

Have a Nice one!
 