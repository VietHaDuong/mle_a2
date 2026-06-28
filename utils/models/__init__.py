from . import logistic_regression, random_forest, svm, xgboost

ALL = [logistic_regression, random_forest, svm, xgboost]


def all_specs():
    return [model.spec() for model in ALL]
