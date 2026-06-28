from xgboost import XGBClassifier


def spec():
    estimator = XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        tree_method='hist',     
        random_state=42,
        n_jobs=-1,
    )
    param_grid = {
        'clf__n_estimators': [200, 400, 600, 800],
        'clf__learning_rate': [0.01, 0.03, 0.05, 0.1],  
        'clf__max_depth': [2, 3, 4, 5, 6],            
        'clf__min_child_weight': [1, 5, 10, 20],  
        'clf__subsample': [0.6, 0.8, 1.0],       
        'clf__colsample_bytree': [0.6, 0.8, 1.0],      
        'clf__gamma': [0, 0.5, 1.0, 5.0],        
        'clf__reg_lambda': [1.0, 5.0, 10.0],         
        'clf__reg_alpha': [0, 0.5, 1.0],       
        'clf__scale_pos_weight': [1, 3, 5, 8],
    }
    return {
        'name': 'xgboost',
        'estimator': estimator,
        'param_grid': param_grid,
        'search': 'random',
        'n_iter': 40,
    }
