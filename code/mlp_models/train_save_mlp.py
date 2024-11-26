"""
This is a python file and not a notebook because I was having trouble
    running the notebook in the background while the mlp models trained. 
"""
import pandas as pd 
import numpy as np
import pickle

from sklearn.neural_network import MLPClassifier
from concurrent.futures import ThreadPoolExecutor

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GridSearchCV
#file = "/scratch/bwright1/weatherAUS_trimmed_continous_normed.csv"
#file = "/home/bwright1/scratch/weatherAUS_full_regression_imputation.csv"
file = "/scratch/bwright1/weatherAUS_regression_and_mean_mode.csv"

from warnings import filterwarnings #to remove warnings about convergence when altering max_iter

def runTuneTest(learner, parameters, X, y):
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

def __do_single_split(train, test, i, X, y, learner, parameters):
    print(f"Executing fold {i}")
    clf = GridSearchCV(learner, parameters, cv=3)
    #print("did_grid_search")
    trainX = X.iloc[train]
    trainY = y.iloc[train]
    clf.fit(trainX, trainY)
    with open("models_w_some_regression_imputation/mlp_fold_"+str(i)+".pkl", "wb") as f:
        pickle.dump(clf, f)
    #print("did_fit")
    testX = X.iloc[test]
    testY = y.iloc[test]
    score = clf.score(testX, testY)
    best_params = clf.best_params_
    return i, score, best_params


def runPipeline(dataSetName):
    """
    Pipeline function for evaluating a MLP Classifier on the given dataset. 
    Calls runTuneTest on the classifiers for hyperparameter tuning, and prints out results
    Params:
        dataSetName (str): The dataset to evaluate the classifiers on
    Returns:
        None
    """
    filterwarnings('ignore') # remove warnings about convergence when altering max_iter
    
    try:
        X, y = __get_dataset(dataSetName)
    except ValueError as e:
        print("Could not retrieve dataset")
        print(e)
        return
    
    print("RUNNING 5-FOLD CV on MLP Classifier")
    print("-----------------------------------")

    #Create MLP classifier and run train/tune/test pipeline
    parameters = {}
    parameters['solver'] = ['lbfgs', 'sgd', 'adam']
    parameters['activation'] = ['relu', 'tanh']
    parameters['hidden_layer_sizes'] = [(10, 5), (10, 5, 2), (10, 10), (10, 10, 10), (10, 10, 10, 5), (5, 2, 1)]
    parameters['random_state'] = [0, 42, 66]
    clf = MLPClassifier()
    MLP_Scores = runTuneTest(clf, parameters, X, y)

    #Report results
    print("Test set results")
    print("----------------")

    print("%s, %s" % ("Fold", "MLP"))
    for i in range(5):
        print("%d, %.3f" % (i, MLP_Scores[i]))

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
        
        X = data.drop(columns=['RainTomorrow'])  # Drop the target column
        y = data['RainTomorrow']  # Define the target column

        #Do as needed modification
    else: 
        print("Invalid data set, use one of the following data sets:")
        print("\train - Australian Rain Data")
        raise ValueError("Invalid argument")
    #X = bunch['data']
    #y = bunch['target']
    #normX = normalize(X) #Do we always need to normalize X???

    return X, y

runPipeline("rain")