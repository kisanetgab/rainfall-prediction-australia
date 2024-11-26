"""
    This is a py file because I was having trouble running jupyter lab in the background.
"""

import pandas as pd 
import numpy as np

import math

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import SGDClassifier
from sklearn.linear_model import LinearRegression

from sklearn.neural_network import MLPClassifier
from concurrent.futures import ThreadPoolExecutor
import _pickle as pickle

from sklearn import svm
# import some validation tools
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RepeatedKFold
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix
from warnings import filterwarnings

file = "/scratch/bwright1/weatherAUS_trimmed_continous_normed.csv"
full_file = "/scratch/bwright1/weatherAUS.csv"

def convert_discrete_to_continous_column(column):
    filterwarnings('ignore')
    unique_values = column.unique()
    print(unique_values)
    num_uniques = len(unique_values)
    print(len(column))
    for i in range(num_uniques):
        indices = np.where(column == unique_values[i])
        column.loc[indices] = i

def convert_discrete_to_continous_column_individualized(column, feature):
    filterwarnings('ignore')
    if (feature == 'WindGustDir') or (feature == 'WindDir3pm') or (feature == 'WindDir9am'):
        directions = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
        value = 0
        for direction in directions:
            indices = np.where(column == direction)
            column.loc[indices] = value
            value += 1
    elif (feature == 'RainToday'):
        labels = ['No', 'Yes']
        value = 0
        for label in labels:
            indices = np.where(column == label)
            column.loc[indices] = value
            value += 1
    else:
        raise KeyError("Invalid Key")

def convert_discrete_rain_columns(X, individualized=False):
    discrete_columns = ['WindGustDir', 'WindDir9am', 'WindDir3pm', 'RainToday']
    #discrete_columns = ['WindGustDir']
    for column in discrete_columns:
        if individualized:
            convert_discrete_to_continous_column_individualized(X[column], column)
        else: 
            convert_discrete_to_continous_column(X[column])

def normalize_column(X):
    """
    You will get overflow problems when calculating exponentials if 
    your feature values are too large.  This function adjusts all values to be
    in the range of 0 to 1 for each column.
    """         
    X = X - X.min() # shift range to start at 0
    normalizedX = X/X.max() # divide by possible range of values so max is now 1
    return normalizedX

def normalize_data(X):
    columns = X.columns
    new = []
    for column in columns:
        # if column in ['WindGustDir', 'WindDir3pm', 'WindDir9am', 'RainToday']:
        #     new.append(X[column])
        #     continue
        new.append(normalize_column(X[column]))
    return pd.DataFrame(new).transpose()

def get_data():
    full_file = "/scratch/bwright1/weatherAUS.csv"
    data = pd.read_csv(full_file)
    
    target = data['RainTomorrow']
    location = data['Location']
    date = data['Date']
    data = data.drop(columns=['RainTomorrow', 'Location', 'Date'])
    convert_discrete_rain_columns(data, True)
    data = normalize_data(data)
    data['Date'] = date
    data['Location'] = location
    data['RainTomorrow'] = target
    data = data.dropna()
    data = data.reset_index(drop=True)
    return data

def runTuneTest_multithreaded(learner, parameters, X, y, continuous=False):
    """
    Uses Stratified K Fold with 5 splits on an Exhaustive Grid Search to tune
        hyperparameters on given learner. Finds best hyperparameters and score 
        for each fold
    Params:
        learner (SKLearn Model): The learner model to be evaluated
        parameters (dict): The hyperparameters to tune
        X (data): The feature values of the dataset to train/test on
        y (data): The label values of the dataset to train/test on
    Returns:
        scores (list): A list of the best score for each fold
    """
    splits = 5
    #print("\t In runTuneTest")
    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=0)
    if continuous:
        skf = RepeatedKFold(n_splits=3, n_repeats=2, random_state=0)
    #print(len(skf.split(X,y)))
    
    scores = []
    with ThreadPoolExecutor(max_workers=splits) as executor:
        i=1
        futures = []
        for train, test in skf.split(X, y):
            futures.append(executor.submit(__do_single_split, train, test, i, X, y, learner, parameters))
            i+=1

        for future in futures:
            j, score, best_params = future.result()
            scores.append(score)
            print(f"\tFold {j}:\n\tBest parameters: {best_params}\n\tTuning Set Score: {score}\n")
        
    return scores

def runTuneTest_singlethread(learner, parameters, X, y, continuous=False):
    """
    Uses Stratified K Fold with 5 splits on an Exhaustive Grid Search to tune
        hyperparameters on given learner. Finds best hyperparameters and score 
        for each fold
    Params:
        learner (SKLearn Model): The learner model to be evaluated
        parameters (dict): The hyperparameters to tune
        X (data): The feature values of the dataset to train/test on
        y (data): The label values of the dataset to train/test on
    Returns:
        scores (list): A list of the best score for each fold
    """
    splits = 5
    #print("\t In runTuneTest")
    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=0)
    if continuous:
        skf = RepeatedKFold(n_splits=3, n_repeats=2, random_state=0)
    #print(len(skf.split(X,y)))
    
    scores = []
    models = []
    i = 1
    for train, test in skf.split(X, y):
        model, score, best_params = __do_single_split(train, test, i, X, y, learner, parameters)
        scores.append(score)
        models.append(model)
        print(f"\tFold {i}:\n\tBest parameters: {best_params}\n\tTuning Set Score: {score}\n")
        i+=1
        
    return scores, models

def __do_single_split(train, test, i, X, y, learner, parameters):
    print(f"Executing fold {i}")
    clf = GridSearchCV(learner, parameters, cv=3)
    #print("did_grid_search")
    trainX = X.iloc[train]
    trainY = y.iloc[train]
    clf.fit(trainX, trainY)
    #print("did_fit")
    testX = X.iloc[test]
    testY = y.iloc[test]
    score = clf.score(testX, testY)
    best_params = clf.best_params_
    return i, score, best_params


## Stole function from Kisanet
def runPipeline(X, y, identifier): 

    print("Running pipeline for", f"'{identifier}'")
    
    rf_classifier = RandomForestClassifier(n_estimators=100)  # Fewer trees
    rf_parameters = {"max_depth": [2], "max_features": [0.5]}
    rf_results = runTuneTest_multithreaded(rf_classifier, rf_parameters, X, y)

    knn_classifier = KNeighborsClassifier()
    knn_parameters = {"weights": ["uniform"], "n_neighbors": [5]}
    knn_results = runTuneTest_multithreaded(knn_classifier, knn_parameters, X, y)

    dt_classifier = DecisionTreeClassifier()
    dt_parameters = {"max_depth": [2]}
    dt_results = runTuneTest_multithreaded(dt_classifier, dt_parameters, X, y)

    sgd_classifier = SGDClassifier(loss='log_loss', max_iter=50, tol=None, penalty=None, eta0=0.1)
    sgd_parameters = {'alpha': [0.01]}
    sgd_results = runTuneTest_multithreaded(sgd_classifier, sgd_parameters, X, y)

    # parameters = {}
    # parameters['solver'] = ['lbfgs', 'sgd', 'adam']
    # parameters['activation'] = ['relu', 'tanh']
    # parameters['hidden_layer_sizes'] = [(10, 5), (10, 5, 2), (10, 10), (10, 10, 10), (10, 10, 10, 5), (5, 2, 1)]
    # parameters['random_state'] = [0, 42, 66]
    # clf = MLPClassifier()
    # mlp_results = runTuneTest_multithreaded(clf, parameters, X, y)

    final_res = [rf_results, knn_results, dt_results, sgd_results] #, mlp_results]
    classifiers = ["RandomForest", "KNN", "DecisionTree", "SGD"] #, "MLP"]

    print(f"Identifier: {identifier}")
    for name, results in zip(classifiers, final_res):
        for fold, acc in enumerate(results, 1):
            print(f"{name}, Fold {fold}: {acc * 100:.2f}%")

def _train_models_for_locations(data):
    locations = data['Location'].unique()
    
    for location in locations:
        chunk = data[data['Location'] == location]
        y = chunk['RainTomorrow']
        X = chunk.drop(columns=['Date', 'RainTomorrow', 'Location'])
        X = X.reset_index(drop=True)
        ## Run pipeline for X
        runPipeline(X, y, location)
        
def train_models_for_locations():
    _train_models_for_locations(get_data())

print("\nTraining Locations\n\n")
train_models_for_locations()

def _train_models_for_seasons(data):
    seasons = {'Spring': [9, 10, 11], 'Summer': [12, 1, 2], 'Fall': [3, 4, 5], 'Winter': [6, 7, 8]}

    data['Date'] = pd.to_datetime(data['Date'])
    
    for season in seasons.keys():
        
        chunk1 = data[data['Date'].dt.month == seasons[season][0]]
        chunk2 = data[data['Date'].dt.month == seasons[season][1]]
        chunk3 = data[data['Date'].dt.month == seasons[season][2]]
        chunk = pd.concat([chunk1, chunk2, chunk3])
        
        y = chunk['RainTomorrow']
        X = chunk.drop(columns=['Date', 'RainTomorrow', 'Location'])
        X = X.reset_index(drop=True)
        
        ## Run pipeline for X
        runPipeline(X, y, season)
        
def train_models_for_seasons():
    _train_models_for_seasons(get_data())

print("\nTraining Seasons\n\n")
train_models_for_seasons()

def _train_models_for_months(data):

    data['Date'] = pd.to_datetime(data['Date'])
    months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
    
    for i in range(1, 13):
        
        chunk = data[data['Date'].dt.month == i]
        
        y = chunk['RainTomorrow']
        X = chunk.drop(columns=['Date', 'RainTomorrow', 'Location'])
        X = X.reset_index(drop=True)
        
        ## Run pipeline for X
        runPipeline(X, y, months[i])

def train_models_for_months():
    _train_models_for_months(get_data())

print("\nTraining Months\n\n")
train_models_for_months()
    