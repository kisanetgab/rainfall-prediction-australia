"""
This is a python file and not a notebook because I was having trouble
    running the notebook in the background

Discrete features should be imputated on using a classifier first.  
"""

import pandas as pd 
import numpy as np
import pickle

from sklearn.ensemble import RandomForestClassifier

from concurrent.futures import ThreadPoolExecutor

from sklearn.model_selection import RepeatedKFold, StratifiedKFold
from sklearn.model_selection import GridSearchCV
other_file = "/scratch/bwright1/weatherAUS_normalized_w_discretes.csv"
file = "/scratch/bwright1/weatherAUS_continous_normalized_no_nans.csv"

from warnings import filterwarnings #to remove warnings about convergence when altering max_iter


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
    models = []
    with ThreadPoolExecutor(max_workers=splits) as executor:
        i=1
        futures = []
        for train, test in skf.split(X, y):
            futures.append(executor.submit(__do_single_split, train, test, i, X, y, learner, parameters))
            i+=1

        i = 1
        for future in futures:
            model, score, best_params = future.result()
            scores.append(score)
            models.append(model)
            print(f"\tFold {i}:\n\tBest parameters: {best_params}\n\tTuning Set Score: {score}\n")
            i+=1
        
    return scores, models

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
    return clf, score, best_params

def _runClassificationPipeline(dataSetName, column):
    """
    This is to test imputation, so we're going to be doing for each discrete column!! Excluding target set
    Pipeline function for evaluating a RF Classifier on the given dataset. 
    Calls runTuneTest on the classifiers for hyperparameter tuning, and prints out results
    Params:
        dataSetName (str): The dataset to evaluate the classifiers on
        column (str): The feature column to predict
    Returns:
        None
    """
    filterwarnings('ignore') # remove warnings about convergence when altering max_iter
    
    try:
        X, y = __get_dataset(dataSetName) ##Need continous values for training
        y = pd.read_csv(other_file)[column] ##Need actual class values for classification
        X = X.drop(columns=[column]) ##Get rid of target
    except ValueError as e:
        print("Could not retrieve dataset")
        print(e)
        return
    
    print("RUNNING 5-FOLD CV on RF Classifier on", column)
    print("-----------------------------------")

    #Create RF Classifer and run train/tune/test pipeline
    parameters = {}
    parameters['n_estimators'] = [25, 50, 100]
    parameters['max_depth'] = [5, 10, 20, 50]
    clf = RandomForestClassifier(n_jobs=-1)
    RFC_Scores, RFC_Models = runTuneTest_multithreaded(clf, parameters, X, y, False)
    RFR_Max = np.max(RFC_Scores)
    RFR_Max_index = np.argmax(RFC_Scores)

    with open("/home/bwright1/scratch/classification_feature_models/"+ column + "_RFC" + ".pkl", "wb") as f:
        model = RFC_Models[RFR_Max_index]
        pickle.dump(model, f)

    #Report results
    print("Test set results")
    print("----------------")

    print("%s, %s" % ("Fold", "RFC"))
    for i in range(5):
        print("%d, %.3f" % (i, RFC_Scores[i]))

def runClassificationPipeline(dataSetName):
    if dataSetName == "rain":
        columns = ['WindGustDir', 'WindDir9am', 'WindDir3pm', 'RainToday']
        #columns = ['Evaporation', 'Sunshine', 'Cloud9am', 'Cloud3pm', 'MinTemp']
        #columns = ['Cloud3pm', 'MinTemp']
        for column in columns:
            _runClassificationPipeline(dataSetName, column)

def convert_discrete_to_continous_column(column):
    filterwarnings('ignore')
    unique_values = column.unique()
    ##print(unique_values)
    num_uniques = len(unique_values)
    ##print(len(column))
    for i in range(num_uniques):
        indices = np.where(column == unique_values[i])
        column.loc[indices] = i

def __get_dataset(dataSetName):
    """
    Loads and modifies the requested dataset (as needed). 
    Params:
        dataSetName (str): The dataset to load and return
    Returns:
        The loaded and modifed (as needed) dataset that the caller requested. 
    """
    # Decide which data set you are using and load that data e.g., as variables X and y
    if dataSetName == "rain": 
        data = pd.read_csv(file)
        
        X = data
        #X = data.drop(columns=['RainTomorrow'])  # Drop the target column
        y = data['RainTomorrow']  # Define the target column
        convert_discrete_to_continous_column(X['RainTomorrow'])
        #Do as needed modification
    else: 
        print("Invalid data set, use one of the following data sets:")
        print("\train - Australian Rain Data")
        raise ValueError("Invalid argument")
    #X = bunch['data']
    #y = bunch['target']
    #normX = normalize(X) #Do we always need to normalize X???

    return X, y

runClassificationPipeline("rain")