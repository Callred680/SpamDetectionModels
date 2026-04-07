import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load trainging and testing data
def LOAD_DATA(file_name):
    # Use pandas to read in csv file for respective filename
    data = pd.read_csv(file_name)

    # Check if labels are correctly included
    if "label" not in data.columns or "text" not in data.columns:
        raise ValueError("CSV incorrectly labled: must include 'label' and 'text' columns")

    # Clean dataset (.dropna) of empty/null values within given subset (columns 'label' and 'text')
    data = data.dropna(subset=["label", "text"])

    # Normalize labels/columns
    data["label"] = data["label"].str.lower().str.strip()   # Tells pandas (.str) to apply string operations to every value (strip = remove spaces)
    data["text"] = data["text"].astype(str) # Converts everything to strings (allows TF-IDF model to function)

    return data
    
# Perform training of model
def TRAIN_MODEL(train_data):
    x_train = train_data["text"]
    y_train = train_data["label"]


    '''
    - Pipeline = sequence of steps (Text -> TF-IDF -> Logistic Regression -> Prediction)
    - "tfidf", TfidVectorizer(...) converts text to numbers, creates numeric vector from assignment of importance scores
        : TF-IDF = Term Frequency-Inverse Documnet Frequency (numberical statistic measuring words importance within a collection/document)
    - lowercase = True converts to lowercase
    - stop_words="english" removes common words (the, is, and, dont help with classification
    - ngram_range=(1,2) tells vectorizer to consider single words and pairs of consecutive words
    - max_features=5000 limits to top 5000 important words to reduce noise/overfitting
    '''
    
    model = Pipeline([
        ("tfidf", TfidfVectorizer( lowercase=True, stop_words="english", ngram_range=(1,2), max_features=5000)),
        ("classifier", LogisticRegression(max_iter=1000))
        ])  # ^^^^ this is the actual ML algorithm being used with set number of training iterations (ensures model converges)

    model.fit(x_train, y_train) # Performs training of model by adjusting internal weights for inputs/correct labels

    return model

# Test model and display relevent metrics
def EVALUATE_MODEL(model, x_test, y_test):
    # test model based on text of testing data
    predictions = model.predict(x_test)

    print("\n--- Model Evaluation ---")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))   # Rounds accuracy of predictions to 4 decimal places after checking with labels of testing data
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))   # Provides a more detailed breakdown of performance (f1-score/recall/support/precision)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))    # Displays confusion matrix (false negatives or false positives)


def PREDICT_MESSAGE(model):
    # Allow user to provide messages to test/use model
    
    print("\n--- Spam Detection Demo ---")
    print("Type a message to classify it.")
    print("Enter 'quit' to stop.\n")

    while True:
        user_input = input("Message: ")

        if user_input.lower() == "quit":
            print("Goodbye")
            break
        
        # Model needs list of messages, not just one string, and returns list of size one
        prediction = model.predict([user_input])[0] # Gives label for provided message
        probabilities = model.predict_proba([user_input])[0]    # Gives confidence scores for provided message
        # ^^^Gives list of probabilities for message^^^^
        
        class_labels = model.classes_   # provides list of labels for each probability
        probability_dict = {}   # Dictionary to store labels and respective probabilities

        # Loop through all labels in class (i.e. 2)
        for i in range(len(class_labels)):
            probability_dict[class_labels[i]] = round(probabilities[i], 4)  # Add to dictionary and round to 4 decimals

        print("Prediction:", prediction)
        print("Probabilities:", probability_dict)
        print()        


# Driver for program, performs model training/testing and predicting
try:
    train_file = "spam_train.csv"
    test_file = "spam_test.csv"
    
    train_data = LOAD_DATA(train_file) # Load training data
    test_data = LOAD_DATA(test_file) # Load test data

    # model = trained ML pipeline
    # x_test = test messages
    # y_test = correct labels
    model = TRAIN_MODEL(train_data)# Tuple is returned, multiple assignments
    
    x_test = test_data["text"]
    y_test = test_data["label"]
    
    EVALUATE_MODEL(model, x_test, y_test)
    PREDICT_MESSAGE(model)

except FileNotFoundError:
    print("Error: One or more files not found")
except Exception as e:
    print("An error occurred: ",e)
