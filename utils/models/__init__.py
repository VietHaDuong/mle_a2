from . import logistic_regression, random_forest, svm

ALL = [logistic_regression, random_forest, svm]


def all_specs():
    return [model.spec() for model in ALL]
