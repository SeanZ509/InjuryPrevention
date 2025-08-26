import pandas as pd
import numpy as np
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample


def load_data():
    df_OG=pd.read_csv('week_approach_maskedID_timeseries.csv')
    return df_OG
    

def preprocess_data(data):
    data = data.drop(['avg training success', 'min training success', 'max training success', 'avg training success.1', 'max training success.1', 'min training success.1'], axis = 1)
    data = data.drop(['avg training success.2', 'max training success.2', 'min training success.2', 'avg exertion', 'min exertion', 'max exertion'], axis = 1)
    data = data.drop(['avg exertion.1', 'min exertion.1', 'max exertion.1', 'avg exertion.2', 'min exertion.2', 'max exertion.2', 'max km one day'], axis = 1)
    data = data.drop(['avg recovery', 'min recovery', 'max recovery', 'avg recovery.1', 'min recovery.1', 'max recovery.1', 'avg recovery.2', 'min recovery.2', 'max recovery.2'], axis = 1)
    data = data.drop(['rel total kms week 0_1', 'rel total kms week 0_2', 'rel total kms week 1_2'], axis = 1)

    data = data.drop(['nr. sessions.1', 'nr. rest days.1', 'total kms.1', 'max km one day.1', 'total km Z3-Z4-Z5-T1-T2.1', 'nr. tough sessions (effort in Z5, T1 or T2).1'], axis = 1)
    data = data.drop(['nr. days with interval session.1', 'total km Z3-4.1', 'max km Z3-4 one day.1', 'total km Z5-T1-T2.1', 'max km Z5-T1-T2 one day.1'], axis = 1)
    data = data.drop(['total hours alternative training.1', 'nr. strength trainings.1'], axis = 1)
    data = data.drop(['nr. sessions.2', 'nr. rest days.2', 'total kms.2', 'max km one day.2', 'total km Z3-Z4-Z5-T1-T2.2', 'nr. tough sessions (effort in Z5, T1 or T2).2'], axis = 1)
    data = data.drop(['nr. days with interval session.2', 'total km Z3-4.2', 'max km Z3-4 one day.2', 'total km Z5-T1-T2.2', 'max km Z5-T1-T2 one day.2'], axis = 1)
    data = data.drop(['total hours alternative training.2', 'nr. strength trainings.2'], axis = 1)

    data = data.copy()
    data = data.set_index('Athlete ID')
    data = data.drop_duplicates()

    minority_class = data[data['injury'] == 1]
    majority_class = data[data['injury'] == 0]

    undersampled_majority_class = resample(majority_class, 
                                        replace=False, 
                                        n_samples=20000, 
                                        random_state=42)

    oversampled_minority_class = resample(minority_class, 
                                        replace=True, 
                                        n_samples=20000, 
                                        random_state=42)

    df_resampled = pd.concat([undersampled_majority_class, oversampled_minority_class], axis=0)
    df_resampled = df_resampled.sample(frac=1, random_state=42)
    return df_resampled


def split_data(data):
    scaler = StandardScaler()

    y = data['injury']
    X = data.drop('injury', axis=1)
    X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size = 0.3, random_state = 0)

    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    return X_train_s, X_test_s, y_train, y_test
    

def train_model(X_train, y_train, best_hyperparameters):
    model = KNeighborsClassifier(n_neighbors=best_hyperparameters[0], weights=best_hyperparameters[1], algorithm=best_hyperparameters[2])
    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    class_report = classification_report(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)
    misclassified_samples = cm.sum() - np.trace(cm)
    
    print("\nClassification Report:")
    print(class_report)

    print("\nMisclassified Samples:")
    print(misclassified_samples, "out of", cm.sum())

    print("\nConfusion Matrix:")
    print(cm)
    
    print('\nTrue Positives(TP) = ', cm[0,0], '\nTrue Negatives(TN) = ', cm[1,1])
    print('\nFalse Positives(FP) = ', cm[0,1], '\nFalse Negatives(FN) = ', cm[1,0])
    
    with open('knn_model.pkl', 'wb') as f:
        pickle.dump(model, f)


def main():
    data = load_data()
    data = preprocess_data(data)
    X_train, X_test, y_train, y_test = split_data(data)
    best_hyperparameters = [3, 'uniform', 'auto']
    model = train_model(X_train, y_train, best_hyperparameters)
    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()